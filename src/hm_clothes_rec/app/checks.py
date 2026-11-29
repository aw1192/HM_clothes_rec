'''
Checks for the live app, run with:  uv run python -m hm_clothes_rec.app.checks

1. equal to the originals, on real customers at the 'test' cutoff: the app's own versions of the user history
   embedding, repurchase scores, ranker features and the whole candidate path must reproduce the original code
2. behaviour of LiveRecommender: randomness, mostly popular cold start, personalisation, no repeats, images, speed
'''

import gc
import time
from datetime import date
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd
import torch

from hm_clothes_rec.app.live_features import LiveFeatureBuilder
from hm_clothes_rec.app.live_sources import (embed_user, flatten, fuse, ordered_items, repurchase_from_history,
                                             two_tower_candidates)
from hm_clothes_rec.models.popularity_model import PopularityModel
from hm_clothes_rec.models.repurchase_model import RepurchaseModel
from hm_clothes_rec.models.retrieval import load_candidates
from hm_clothes_rec.models.two_tower_model import TwoTowerRetrieval
from hm_clothes_rec.paths import CANDIDATES_DIR, INDEXED_DIR, MODEL_DIR
from hm_clothes_rec.ranker.features import CAT_COLS, FEATURE_COLS, USER_CAT_COLS, Candidates, FeatureBuilder
from hm_clothes_rec.retrieve_clean.splits import INTERACTIONS, SPLITS

TARGET = 'test'
N_USERS = 20
TWO_TOWER_COLS = ['club_member_status', 'fashion_news_frequency', 'postal_code', 'age_bucket']


def report(name, ok, detail=''):
    print(f'[{"PASS" if ok else "FAIL"}] {name} {detail}')
    return ok


def real_users():
    '''N_USERS test-week users with candidates, their history before the cutoff and their attributes'''
    cands = load_candidates(CANDIDATES_DIR / f'{TARGET}.npz')
    rows = np.random.default_rng(0).choice(len(cands['user_ids']), N_USERS, replace=False)
    rows.sort()
    users = cands['user_ids'][rows]
    cutoff = SPLITS[TARGET][0]
    con = duckdb.connect()
    con.register('u', pd.DataFrame({'user_id': users}))
    history = con.sql(f'''SELECT * FROM read_parquet('{INTERACTIONS}')
                          WHERE t_dat < DATE '{cutoff}' AND user_id IN (SELECT user_id FROM u)''').df()
    cats = con.sql(f'''SELECT user_id, {', '.join(TWO_TOWER_COLS)} FROM read_parquet('{INDEXED_DIR / 'customers_indexed.parquet'}')
                       WHERE user_id IN (SELECT user_id FROM u)''').df().set_index('user_id')
    con.close()
    return cands, rows, users, cutoff, history, cats


def check_originals():
    cands, rows, users, cutoff, history, cats = real_users()
    day = (cutoff - date(1970, 1, 1)).days
    ok = True

    # ---- two tower: embed_user vs the original user_features -> user_forward ----
    model = TwoTowerRetrieval.load(MODEL_DIR / 'two_tower.pt', device='cpu') # full model, with real history
    item_emb = np.load(MODEL_DIR / 'two_tower_item_emb.npy')
    with torch.no_grad():
        ref = model.user_forward(model.user_features(torch.as_tensor(users), day)).numpy()
    live = np.stack([embed_user(model, cats.loc[u].to_dict(), ordered_items(history[history.user_id == u])) for u in users])
    diff = float(np.abs(ref - live).max())
    ok &= report('two tower user embedding', diff < 1e-4, f'max abs diff {diff:.2e}')

    tt = [two_tower_candidates(model, item_emb, cats.loc[u].to_dict(), history[history.user_id == u]) for u in users]
    ref_ids, _ = model.predict(users, day, k=400, item_emb=item_emb)
    overlap = np.mean([len(set(t[0][0]) & set(r)) / 400 for t, r in zip(tt, ref_ids)])
    ok &= report('two tower top 400', overlap > 0.995, f'overlap with original predict {overlap:.4f}')
    del model
    gc.collect()

    # ---- repurchase ----
    ref_ids, ref_scores = RepurchaseModel().fit(TARGET).predict(users, k=400)
    rep = [repurchase_from_history(history[history.user_id == u], cutoff) for u in users]
    same_ids = all((r[0][0] == ref_ids[i]).all() for i, r in enumerate(rep))
    sdiff = max(float(np.abs(r[1][0] - ref_scores[i]).max()) for i, r in enumerate(rep))
    ok &= report('repurchase', same_ids and sdiff < 1e-4, f'same ids {same_ids}, max score diff {sdiff:.2e}')

    # ---- candidates: live sources + original fusion vs data/candidates/test.npz ----
    pop_ids, pop_scores = PopularityModel().fit(TARGET).predict(users, k=400)
    n_items = len(item_emb)
    overlaps = []
    for i, u in enumerate(users):
        sources = {'two_tower': tt[i], 'popularity': (np.array(pop_ids[i:i + 1]), np.array(pop_scores[i:i + 1])),
                   'repurchase': rep[i]}
        merged = fuse(int(u), sources, n_items)
        overlaps.append(len(set(merged['item_ids'][0]) & set(cands['item_ids'][rows[i]])) / 400)
    ok &= report('fused 400 candidates', min(overlaps) > 0.99, f'min overlap with test.npz {min(overlaps):.4f}')

    # ---- ranker features: LiveFeatureBuilder vs the original FeatureBuilder ----
    c = Candidates(TARGET)
    flat = pd.concat([c.flat(r, r + 1) for r in rows], ignore_index=True)
    fb = FeatureBuilder(TARGET, users)
    ref_frame = fb.frame(flat)
    item_feats = fb.con.sql('SELECT * FROM item_feats').df()
    fb.close()
    live_fb = LiveFeatureBuilder(cutoff, item_feats, target=TARGET)
    live_fb.set_user(history, cats.reset_index()[['user_id'] + USER_CAT_COLS])
    live_frame = live_fb.frame(flat)
    live_fb.close()
    bad = []
    for col in FEATURE_COLS:
        a, b = ref_frame[col].to_numpy(), live_frame[col].to_numpy()
        same = (a == b).all() if col in CAT_COLS else np.allclose(a, b, rtol=1e-5, atol=1e-6, equal_nan=True)
        if not same:
            bad.append(col)
    ok &= report('ranker features', not bad and len(ref_frame) == len(live_frame),
                 f'{len(FEATURE_COLS)} columns, {len(ref_frame):,} rows' + (f', differ: {bad}' if bad else ''))
    return ok


def check_behaviour():
    from hm_clothes_rec.app.recommender import CART_SIZE, EXPLORE_SHARE, N_ROUNDS, N_SHOW, LiveRecommender

    t = time.time()
    rec = LiveRecommender.load()
    print(f'       load {time.time() - t:.1f}s')
    ok = True

    a = rec.recommend([], rng=np.random.default_rng(1))
    b = rec.recommend([], rng=np.random.default_rng(2))
    popular = set(rec.popular_mix(rec.section_shares([]))[0][0]) # the cold start's section-balanced best sellers
    share_pop = np.mean([i in popular for i in a.item_id])
    shared = len(set(a.item_id) & set(b.item_id))
    ok &= report('shows N_SHOW items', len(a) == N_SHOW == a.item_id.nunique(), f'{len(a)} distinct items')
    ok &= report('cold start varies by seed', shared < 0.8 * N_SHOW, f'{shared}/{N_SHOW} shared between two seeds')
    ok &= report('cold start mostly popular', share_pop >= 0.6, f'{share_pop:.0%} from the section best sellers')
    sections = a.index_group_name.value_counts()
    ok &= report('cold start covers every section', sections.get('Menswear', 0) >= 10 and len(sections) == 5,
                 str(sections.to_dict()))

    # a men's shopper: picks menswear whenever shown -> the page follows into menswear, with variety inside it
    rng = np.random.default_rng(5)
    carts, shown = [], a
    for _ in range(3):
        mine = shown.item_id[shown.index_group_name == 'Menswear'].tolist()
        carts.append((mine + [i for i in shown.item_id if i not in mine])[:CART_SIZE])
        shown = rec.recommend(carts, rng=rng)
    men = shown[shown.index_group_name == 'Menswear']
    ok &= report('follows the section', len(men) >= 0.7 * N_SHOW and men.product_type_name.nunique() >= 8,
                 f'after 3 men\'s carts: {len(men)}/{N_SHOW} menswear, {men.product_type_name.nunique()} types among them')

    # personalisation: a cart of 5 trousers -> more trousers than the cold start
    trousers = [i for i in rec.popularity['item_id'] if rec.catalog.at[i, 'product_type_name'] == 'Trousers'][:CART_SIZE]
    after = rec.recommend([trousers], rng=np.random.default_rng(3))
    share_before = np.mean(a.product_type_name == 'Trousers')
    share_after = np.mean(after.product_type_name == 'Trousers')
    ok &= report('follows the picks', share_after > share_before, f'trousers {share_before:.0%} -> {share_after:.0%} of shown')

    # a full 10 round session with random picks from what is shown
    rng = np.random.default_rng(4)
    carts, times, repeats, missing, n_types, new_slots = [], [], 0, 0, [], []
    shown = rec.recommend(carts, rng=rng)
    for _ in range(N_ROUNDS):
        carts.append(rng.choice(shown.item_id.to_numpy(), CART_SIZE, replace=False).tolist())
        t = time.time()
        shown = rec.recommend(carts, rng=rng)
        times.append(time.time() - t)
        repeats += len({i for c in carts for i in c} & set(shown.item_id))
        missing += sum(not Path(p).exists() for p in shown.image)
        n_types.append(shown.product_type_name.nunique())
        picked_types = {rec.catalog.at[i, 'product_type_name'] for c in carts for i in c}
        new_slots.append(int((~shown.product_type_name.isin(picked_types)).sum()))
    ok &= report('no repeats from carts', repeats == 0, f'{repeats} repeats over {N_ROUNDS} rounds')
    ok &= report('variety of product types', min(n_types) >= 12, f'{min(n_types)}-{max(n_types)} types per page')
    ok &= report('room for new types', min(new_slots) >= EXPLORE_SHARE * N_SHOW,
                 f'at least {min(new_slots)}/{N_SHOW} items from types not picked yet')
    ok &= report('every shown item has an image', missing == 0, f'{missing} missing files')
    ok &= report('speed', max(times) < 1.5, f'recommend {np.mean(times):.2f}s mean, {max(times):.2f}s max')
    return ok


if __name__ == '__main__':
    ok = check_originals()
    gc.collect()
    ok &= check_behaviour()
    print('\nALL PASS' if ok else '\nSOME CHECKS FAILED')
