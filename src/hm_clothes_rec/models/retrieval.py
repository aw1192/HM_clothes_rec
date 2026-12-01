'''
Full retrieval stage: two tower + popularity + repurchase candidates, merged into one list per user for the ranker.

Each source returns its own top k. Scores are on different scales (cosine similarity, weighted sales counts,
weighted repurchase counts), so each source is normalized to [0, 1] per user first:
    two tower:   min-max over the user's own top k   (cosine can be negative)
    popularity:  score / top score                    (counts are >= 0, keeps how far behind the top an item is)
    repurchase:  score / the user's top score
then fused score = sum over sources of weight * normalized score. An item several sources recommend gets the sum,
so it rises above items only one source found. The top `k` (400) by fused score are kept per user.

    pipe = RetrievalPipeline()
    cands = pipe.retrieve(user_ids, 'train_rank')   # dict of (n_users, 400) arrays, see retrieve()
    save_candidates(cands, CANDIDATES_DIR / 'train_rank.npz')
'''

from datetime import date

import numpy as np

from hm_clothes_rec.models.popularity_model import PopularityModel
from hm_clothes_rec.models.repurchase_model import RepurchaseModel
from hm_clothes_rec.models.two_tower_model import TwoTowerRetrieval
from hm_clothes_rec.paths import CANDIDATES_DIR, MODEL_DIR
from hm_clothes_rec.retrieve_clean.splits import SPLITS

PAD = -1
SOURCES = ('two_tower', 'popularity', 'repurchase')


def _normalize(scores, valid, how):
    '''
    scores, valid: (n_users, k) float scores and a mask of real (non padded) slots
    how: 'minmax' or 'max', per user (row). padded slots come out 0
    '''
    s = np.where(valid, scores, np.nan).astype(np.float32)
    hi = np.nanmax(np.where(valid.any(1, keepdims=True), s, 0), axis=1, keepdims=True)
    if how == 'minmax':
        lo = np.nanmin(np.where(valid.any(1, keepdims=True), s, 0), axis=1, keepdims=True)
        out = (s - lo) / np.where(hi > lo, hi - lo, 1)
    else:
        out = s / np.where(hi > 0, hi, 1)
    return np.nan_to_num(out, nan=0.0)


class RetrievalPipeline:
    def __init__(self, two_tower_name='two_tower', k_two_tower=400, k_popularity=400, k_repurchase=400, k=400,
                 weights=None, device=None):
        '''
        two_tower_name: weights file in models/ without .pt. uses models/{name}_item_emb.npy if it exists
        k_two_tower, k_popularity, k_repurchase: how many candidates each source contributes before merging
        k: candidates kept per user after merging, by fused score
        weights: {source: weight} for the fused score. default repurchase 2, others 1: on train_rank that keeps
                 recall@400 the same (0.274) but lifts recall@12 of the fused order from 0.045 to 0.053
        '''
        self.k_source = {'two_tower': k_two_tower, 'popularity': k_popularity, 'repurchase': k_repurchase}
        self.k = k
        self.weights = {'two_tower': 1.0, 'popularity': 1.0, 'repurchase': 2.0} | (weights or {})

        self.two_tower = TwoTowerRetrieval.load(MODEL_DIR / f'{two_tower_name}.pt', device=device)
        emb_path = MODEL_DIR / f'{two_tower_name}_item_emb.npy'
        self.item_emb = np.load(emb_path) if emb_path.exists() else None
        self.n_items = self.two_tower.item_cat.size(0)

    def source_candidates(self, user_ids, target):
        '''
        runs every source for target ('train_rank' or 'test'), each only on purchases before the target's first day
        returns {source: (item_ids, raw_scores)}, each (n_users, k_source), padded with -1 / 0
        '''
        cutoff = SPLITS[target][0]
        cutoff_day = (cutoff - date(1970, 1, 1)).days

        out = {}
        out['two_tower'] = self.two_tower.predict(user_ids, cutoff_day, k=self.k_source['two_tower'], item_emb=self.item_emb)
        pop_ids, pop_scores = PopularityModel().fit(target).predict(user_ids, k=self.k_source['popularity'])
        out['popularity'] = np.ascontiguousarray(pop_ids), np.ascontiguousarray(pop_scores)
        out['repurchase'] = RepurchaseModel().fit(target).predict(user_ids, k=self.k_source['repurchase'])
        return out

    def merge(self, user_ids, sources, chunk_size=5_000):
        '''
        sources: output of source_candidates
        returns dict of (n_users, k) arrays, row i = user_ids[i], best fused score first, padded with -1 / 0 / nan:
            item_ids            int32
            score               float32 fused score (sum of weighted normalized scores)
            n_sources           int8, how many sources recommended the item
            {source}_score      float32 raw score from that source, nan if it did not recommend the item
            {source}_rank       int16 0 based rank in that source's list, -1 if not recommended
        '''
        n = len(user_ids)
        out = {
            'user_ids': np.asarray(user_ids, dtype=np.int64),
            'item_ids': np.full((n, self.k), PAD, dtype=np.int32),
            'score': np.zeros((n, self.k), dtype=np.float32),
            'n_sources': np.zeros((n, self.k), dtype=np.int8),
        }
        for s in SOURCES:
            out[f'{s}_score'] = np.full((n, self.k), np.nan, dtype=np.float32)
            out[f'{s}_rank'] = np.full((n, self.k), -1, dtype=np.int16)

        how = {'two_tower': 'minmax', 'popularity': 'max', 'repurchase': 'max'}
        for lo in range(0, n, chunk_size):
            hi = min(lo + chunk_size, n)
            rows = np.arange(hi - lo)

            # flatten every (user, item) suggestion of every source in this chunk into one long list
            keys, fused, src_idx, raw, rank = [], [], [], [], []
            for si, s in enumerate(SOURCES):
                ids, sc = sources[s][0][lo:hi], sources[s][1][lo:hi]
                valid = ids >= 0
                norm = _normalize(sc, valid, how[s]) * self.weights[s]
                r = np.broadcast_to(np.arange(ids.shape[1]), ids.shape)
                keys.append((rows[:, None] * self.n_items + ids)[valid])
                fused.append(norm[valid])
                src_idx.append(np.full(valid.sum(), si, dtype=np.int8))
                raw.append(sc[valid])
                rank.append(r[valid])
            keys, fused, src_idx = np.concatenate(keys), np.concatenate(fused), np.concatenate(src_idx)
            raw, rank = np.concatenate(raw), np.concatenate(rank)

            # duplicates: same (user, item) from several sources -> one candidate, normalized scores summed
            uniq, inv = np.unique(keys, return_inverse=True)
            total = np.bincount(inv, weights=fused, minlength=len(uniq)).astype(np.float32)
            n_src = np.bincount(inv, minlength=len(uniq)).astype(np.int8)
            per_src_raw = np.full((len(SOURCES), len(uniq)), np.nan, dtype=np.float32)
            per_src_rank = np.full((len(SOURCES), len(uniq)), -1, dtype=np.int16)
            per_src_raw[src_idx, inv] = raw
            per_src_rank[src_idx, inv] = rank

            # top k per user by fused score (ties: lower item id first, deterministic)
            u_row, u_item = uniq // self.n_items, uniq % self.n_items
            order = np.lexsort((u_item, -total, u_row)) # by row, then score desc, then item
            u_row_s = u_row[order]
            starts = np.searchsorted(u_row_s, rows)
            pos = np.arange(len(order)) - starts[u_row_s] # rank within the user
            keep = pos < self.k
            sel, r_out, c_out = order[keep], u_row_s[keep] + lo, pos[keep]

            out['item_ids'][r_out, c_out] = u_item[sel]
            out['score'][r_out, c_out] = total[sel]
            out['n_sources'][r_out, c_out] = n_src[sel]
            for si, s in enumerate(SOURCES):
                out[f'{s}_score'][r_out, c_out] = per_src_raw[si, sel]
                out[f'{s}_rank'][r_out, c_out] = per_src_rank[si, sel]
        return out

    def retrieve(self, user_ids, target):
        '''source_candidates + merge, see merge for the returned arrays'''
        return self.merge(user_ids, self.source_candidates(user_ids, target))


def save_candidates(cands, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    np.savez(path, **cands)
    return path


def load_candidates(path):
    with np.load(path) as f:
        return {name: f[name] for name in f.files}


if __name__ == '__main__':
    from hm_clothes_rec.evaluate import candidate_recall, load_truth

    pipe = RetrievalPipeline()
    for target in ('train_rank', 'test'):
        # users who bought in the target week: the ranker trains on (train_rank) / is scored on (test) them
        truth = load_truth(target)
        users = np.fromiter(truth, dtype=np.int64)
        cands = pipe.retrieve(users, target)
        path = save_candidates(cands, CANDIDATES_DIR / f'{target}.npz')

        r = candidate_recall([cands['item_ids']], users, truth)
        multi = (cands['n_sources'] > 1).sum() / (cands['item_ids'] >= 0).sum()
        print(f'{target:10} {len(users):,} users | recall@{pipe.k} {r["recall"]:.4f} | '
              f'avg candidates {r["avg_candidates"]:.0f} | {multi:.1%} from 2+ sources -> {path}')
