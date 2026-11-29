'''
LiveRecommender: the trained pipeline for a brand-new user who builds a purchase history in carts.

    rec = LiveRecommender.load()
    shown = rec.recommend([])                            # cold start: 50 mostly popular items
    shown = rec.recommend([[3, 17, 98, 1200, 5501]])     # after cart 1, and so on

carts: list of carts, oldest first, each a list of item ids. Cart j of n is dated
SERVE_CUTOFF - 1 day - (n - 1 - j) * cart_gap_days (22 = the median gap between a real customer's shopping days),
priced at the item's recent median price, bought online. User attributes = the most common values (defaults.json).

pipeline per call (all trained models / original code, see live_sources.py and live_features.py):
    two tower + popularity + repurchase -> original fusion -> 400 candidates -> original ranker features -> ranker
then the display policy (select): drop items without an image or already in a cart, sample N_SHOW with a
temperature (Gumbel top-k on standardized ranker scores) with a penalty for repeating a product type, a per type
cap, and EXPLORE_SHARE of the page kept for product types not in any cart yet
'''

import json
import threading
from datetime import timedelta

import lightgbm as lgb
import numpy as np
import pandas as pd

from hm_clothes_rec.app.build_assets import APP_DIR
from hm_clothes_rec.app.live_features import LiveFeatureBuilder
from hm_clothes_rec.app.live_sources import (K_SOURCE, flatten, fuse, load_two_tower, repurchase_from_history,
                                             two_tower_candidates)
from hm_clothes_rec.app.serve_target import SERVE_CUTOFF, register_serve_target
from hm_clothes_rec.models.retrieval import PAD
from hm_clothes_rec.paths import MODEL_DIR, ROOT
from hm_clothes_rec.ranker.features import USER_CAT_COLS

LIVE_USER = -1 # user id of the live user, not a real customer
N_SHOW = 50 # items per round, and on the final page
CART_SIZE = 5
N_ROUNDS = 10

# ---- variety on the page (the display policy, not the model) ----
# without these the page collapses onto the picked types round after round (pick trousers -> more trousers ->
# pick trousers): 18 product types at the cold start but only 8-10 by round 3, although the 400 candidates
# still hold ~25 types
T_START, T_END, T_FINAL = 1.0, 0.5, 0.35 # sampling temperature: round 1 -> round 10, then the final page
# simulated 10-round sessions: ~18 product types per page, the user's favourite type up to ~11 of 50
TYPE_PENALTY = 0.25 # each item of a type already on the page lowers the next one's standardized score by this
MAX_PER_TYPE_COLD, MAX_PER_TYPE = 5, 12 # hard cap per product type: cold start / once there are carts
EXPLORE_SHARE = 0.2 # share of the page kept for product types the user has not picked in any cart yet

# ---- sections (index_group_name) ----
# H&M's best sellers are ~65% Ladieswear and ~3% Menswear, so without this a men's shopper never gets started.
# each section gets a share of the page: SECTION_PRIOR at the cold start, then following the carts
# (share = (items picked from the section + SECTION_SMOOTHING * prior) / (items picked + SECTION_SMOOTHING)):
# one men's cart -> ~60% menswear, six -> ~90%. variety and new types are then found within each section
SECTION_PRIOR = {'Ladieswear': 0.24, 'Menswear': 0.24, 'Divided': 0.24, 'Sport': 0.16, 'Baby/Children': 0.12}
SECTION_SMOOTHING = 5
K_LIVE = 1200 # fused candidates kept (the whole union of the 3 sources), so every section's popular items get scored


def temperature_for(n_carts):
    '''n_carts done so far: 0 = cold start (T_START) ... 9 = last round (T_END), 10 = final picks (T_FINAL)'''
    if n_carts >= N_ROUNDS:
        return T_FINAL
    return T_START * (T_END / T_START) ** (n_carts / (N_ROUNDS - 1))


def allocate(shares, n, available):
    '''
    split n slots over sections by shares (largest remainder), never more than a section has available;
    slots a section can't fill go to the others in proportion to their shares
    '''
    quota = {s: 0 for s in shares}
    left = n
    while left > 0:
        open_ = {s: w for s, w in shares.items() if available.get(s, 0) > quota[s] and w > 0}
        if not open_:
            break
        total = sum(open_.values())
        exact = {s: left * w / total for s, w in open_.items()}
        add = {s: min(int(x), available[s] - quota[s]) for s, x in exact.items()}
        if sum(add.values()) == 0: # remainders only: one slot each, biggest remainder first
            for s in sorted(open_, key=lambda s: exact[s] - int(exact[s]), reverse=True)[:left]:
                add[s] = 1
        for s, a in add.items():
            quota[s] += a
        left = n - sum(quota.values())
    return quota


def select(pool, n, temperature, rng, picked_types=frozenset(), cold=True, cap=None, n_explore=None):
    '''
    pick n rows of pool (ranker score 'pred', 'product_type_name' code), in display order.
    sampling: Gumbel top-k on the standardized score / temperature (T -> 0 = the ranker's own order), chosen one
    at a time so every item of a type already chosen costs the next one TYPE_PENALTY, with a hard per type cap.
    once there are carts, EXPLORE_SHARE of the slots go to types not in picked_types, spread through the page.
    cap: per type cap, default MAX_PER_TYPE_COLD / MAX_PER_TYPE
    n_explore: explore slots, default round(EXPLORE_SHARE * n) (0 at the cold start)
    returns (row positions in pool, set of the positions that came from the explore slots)
    '''
    if n <= 0 or len(pool) == 0:
        return [], set()
    z = ((pool['pred'] - pool['pred'].mean()) / (pool['pred'].std() + 1e-9)).fillna(0).to_numpy()
    noise = rng.gumbel(size=len(pool))
    types = pool['product_type_name'].to_numpy()
    cap = cap if cap is not None else (MAX_PER_TYPE_COLD if cold else MAX_PER_TYPE)
    is_new = ~np.isin(types, list(picked_types)) if picked_types else np.ones(len(pool), bool)
    if n_explore is None:
        n_explore = 0 if cold else int(round(EXPLORE_SHARE * n))

    taken = np.zeros(len(pool), bool)
    count = {}

    def take(k, allowed):
        out = []
        for _ in range(k):
            penalty = np.array([count.get(t, 0) for t in types], dtype=float)
            ok = allowed & ~taken & (penalty < cap)
            if not ok.any():
                ok = allowed & ~taken # cap would leave the page short: drop it
                if not ok.any():
                    break
            score = np.where(ok, (z - TYPE_PENALTY * penalty) / max(temperature, 1e-6) + noise, -np.inf)
            i = int(np.argmax(score))
            taken[i] = True
            count[types[i]] = count.get(types[i], 0) + 1
            out.append(i)
        return out

    explore = take(n_explore, is_new)
    main = take(n - len(explore), np.ones(len(pool), bool))
    # spread the explore picks evenly through the page instead of putting them all at the end
    order = list(main)
    for j, i in enumerate(explore):
        order.insert(min(len(order), (j + 1) * len(order) // (len(explore) + 1) + j), i)
    return order, set(explore)


class LiveRecommender:
    def __init__(self, two_tower, item_emb, ranker, feature_cols, item_feats, popularity, catalog, defaults):
        self.two_tower, self.item_emb, self.ranker, self.feature_cols = two_tower, item_emb, ranker, feature_cols
        self.popularity, self.catalog, self.defaults = popularity, catalog, defaults
        self.n_items = len(item_emb)
        self.cutoff = SERVE_CUTOFF
        self.gap = timedelta(days=defaults['cart_gap_days'])
        self.user_cats = defaults['user_cats'] # {col: code}, the two tower's user cols (ranker uses a subset)
        self.price = item_feats.set_index('item_id')['i_price'] # recent median price per item
        self.item_type = item_feats.set_index('item_id')['product_type_name'] # product type code, as in the ranker frame
        self.section = catalog['index_group_name'] # item_id -> section name
        # each section's own best sellers, best first (popularity.parquet = every item sold in the window)
        pop = popularity.assign(section=self.section.loc[popularity['item_id']].to_numpy())
        self.popular_by_section = {s: g[['item_id', 'score']].reset_index(drop=True) for s, g in pop.groupby('section')}
        self.features = LiveFeatureBuilder(self.cutoff, item_feats)
        self._lock = threading.Lock()

    @classmethod
    def load(cls, device='cpu'):
        register_serve_target()
        two_tower = load_two_tower(MODEL_DIR / 'two_tower.pt', device=device) # without the 31M real transactions
        meta = json.loads((MODEL_DIR / 'ranker_meta.json').read_text())
        catalog = pd.read_parquet(APP_DIR / 'catalog.parquet')
        catalog['image'] = [str(ROOT / p) for p in catalog['image']]
        return cls(
            two_tower=two_tower,
            item_emb=np.load(MODEL_DIR / 'two_tower_item_emb.npy'),
            ranker=lgb.Booster(model_file=str(MODEL_DIR / 'ranker.txt')),
            feature_cols=meta['feature_cols'],
            item_feats=pd.read_parquet(APP_DIR / 'item_feats.parquet'),
            popularity=pd.read_parquet(APP_DIR / 'popularity.parquet'),
            catalog=catalog.set_index('item_id'),
            defaults=json.loads((APP_DIR / 'defaults.json').read_text()),
        )

    # ======================= HISTORY =======================

    def history(self, carts):
        '''carts -> purchase rows like transactions_indexed, newest cart on the day before the cutoff'''
        last = self.cutoff - timedelta(days=1)
        rows = [(LIVE_USER, int(item), last - (len(carts) - 1 - j) * self.gap, float(self.price[item]), 2)
                for j, cart in enumerate(carts) for item in cart]
        return pd.DataFrame(rows, columns=['user_id', 'item_id', 't_dat', 'price', 'sales_channel_id'])

    # ======================= PIPELINE =======================

    def section_shares(self, carts):
        '''share of the page per section: SECTION_PRIOR at the cold start, then following the carts'''
        counts = pd.Series([self.section[i] for cart in carts for i in cart]).value_counts()
        n = int(counts.sum())
        return {s: (counts.get(s, 0) + SECTION_SMOOTHING * p) / (n + SECTION_SMOOTHING) for s, p in SECTION_PRIOR.items()}

    def popular_mix(self, shares, k=K_SOURCE):
        '''
        the popularity source for this user: each section's own best sellers in proportion to shares, (1, k) ids +
        scores (the original sales scores), best first. the global top k would be ~65% Ladieswear
        '''
        available = {s: len(self.popular_by_section.get(s, ())) for s in shares}
        quota = allocate(shares, k, available)
        mix = pd.concat([self.popular_by_section[s].head(q) for s, q in quota.items() if q > 0])
        mix = mix.sort_values(['score', 'item_id'], ascending=[False, True])
        ids, scores = np.full((1, k), PAD, dtype=np.int32), np.zeros((1, k), dtype=np.float32)
        ids[0, :len(mix)], scores[0, :len(mix)] = mix['item_id'].to_numpy(), mix['score'].to_numpy()
        return ids, scores

    def candidates(self, carts, shares=None):
        '''fused candidates (the whole union, K_LIVE) with ranker features and the ranker score ('pred'), best first'''
        hist = self.history(carts)
        shares = shares or self.section_shares(carts)
        sources = {
            'two_tower': two_tower_candidates(self.two_tower, self.item_emb, self.user_cats, hist),
            'popularity': self.popular_mix(shares),
            'repurchase': repurchase_from_history(hist, self.cutoff),
        }
        cands = flatten(fuse(LIVE_USER, sources, self.n_items, k=K_LIVE), self.n_items)

        cats = pd.DataFrame([{'user_id': LIVE_USER, **{c: self.user_cats[c] for c in USER_CAT_COLS}}])
        with self._lock: # one shared duckdb connection holds the live user's tables: one request at a time
            self.features.set_user(hist, cats)
            frame = self.features.frame(cands)
        frame['pred'] = self.ranker.predict(frame[self.feature_cols])
        return frame.sort_values('pred', ascending=False).reset_index(drop=True)

    def recommend(self, carts, n=N_SHOW, temperature=None, rng=None):
        '''
        carts: list of lists of item ids, oldest first. returns n rows (DataFrame) to show, in display order:
        item_id, article_id, prod_name, product_type_name, colour_group_name, index_group_name, image, why, pred
        '''
        temperature = temperature_for(len(carts)) if temperature is None else temperature
        rng = rng if rng is not None else np.random.default_rng()
        shares = self.section_shares(carts)
        frame = self.candidates(carts, shares)

        picked = {int(i) for cart in carts for i in cart}
        pool = frame[(frame['has_image'] == 1) & ~frame['item_id'].isin(picked)].reset_index(drop=True)
        pool['section'] = self.section.loc[pool['item_id']].to_numpy()
        picked_types = set(self.item_type[list(picked)]) if picked else set()

        # slots per section, then variety + new types chosen within each section
        quota = allocate(shares, n, pool['section'].value_counts().to_dict())
        base_cap = MAX_PER_TYPE if carts else MAX_PER_TYPE_COLD
        # EXPLORE_SHARE of the whole page for new types, split over sections like the page (only where new types exist)
        is_new = ~pool['product_type_name'].isin(picked_types)
        new_avail = {sec: min(q, int((is_new & (pool['section'] == sec)).sum())) for sec, q in quota.items()}
        n_new = allocate({sec: q for sec, q in quota.items()}, int(round(EXPLORE_SHARE * n)) if carts else 0, new_avail)
        keyed, explore = [], set()
        for s, q in quota.items():
            if q == 0:
                continue
            sub = pool.index[pool['section'] == s]
            cap = max(2, int(np.ceil(base_cap * q / n)))
            order, exp = select(pool.loc[sub].reset_index(drop=True), q, temperature, rng, picked_types,
                                cold=not carts, cap=cap, n_explore=n_new.get(s, 0))
            rows = sub[order]
            explore |= set(sub[list(exp)])
            # interleave sections evenly down the page, each section keeps its own order
            keyed += [((j + 0.5) / q + rng.uniform(0, 1e-3), r) for j, r in enumerate(rows)]
        chosen = [r for _, r in sorted(keyed)]

        out = pool.loc[chosen, ['item_id', 'pred', 'two_tower_rank', 'popularity_rank', 'repurchase_rank']]
        out['why'] = ['something new for you' if i in explore else self._why(r, bool(carts))
                      for i, r in zip(chosen, out.itertuples())]
        info = self.catalog.loc[out['item_id'], ['article_id', 'prod_name', 'product_type_name', 'colour_group_name',
                                                 'index_group_name', 'image']]
        return pd.concat([out.reset_index(drop=True), info.reset_index(drop=True)], axis=1)

    @staticmethod
    def _why(row, has_history):
        two_tower, popular = row.two_tower_rank >= 0, row.popularity_rank >= 0
        if not has_history:
            return 'popular now' if popular else 'trending pick'
        if two_tower and popular:
            return 'popular + matches your picks'
        return 'matches your picks' if two_tower else 'popular now'
