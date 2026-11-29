'''
Retrieval for a live user who only exists as a purchase history DataFrame (no user_id in the data).

Reuses the trained / original code wherever it does not assume a real user_id:
    two tower   the loaded TwoTowerRetrieval's own modules; embed_user reproduces user_history for a given item list
    popularity  precomputed by the original PopularityModel at the serve cutoff (build_assets.py)
    repurchase  repurchase_from_history: the same weighting as RepurchaseModel, on a DataFrame
    fusion      the original RetrievalPipeline.merge
    flattening  the original Candidates.flat
checks.py verifies embed_user / repurchase_from_history against the originals on real customers.

history DataFrame columns (same as transactions_indexed): user_id, item_id, t_dat (date), price, sales_channel_id
'''

from contextlib import contextmanager

import numpy as np
import pandas as pd
import torch

from hm_clothes_rec.models import two_tower_model
from hm_clothes_rec.models.retrieval import PAD, RetrievalPipeline
from hm_clothes_rec.models.two_tower_model import TwoTowerRetrieval
from hm_clothes_rec.ranker.features import Candidates

K_SOURCE = 400 # candidates per source, as in RetrievalPipeline's defaults
K = 400 # kept after fusion
FUSION_WEIGHTS = {'two_tower': 1.0, 'popularity': 1.0, 'repurchase': 2.0} # RetrievalPipeline's default weights
REPURCHASE_HALF_LIFE = 30 # RepurchaseModel's default


# ======================= TWO TOWER =======================

@contextmanager
def _no_purchase_history():
    '''
    TwoTowerRetrieval.__init__ loads all 31M real transactions (its only duckdb call) for real users' histories.
    A live user's history is passed in directly, so while loading the model here that one query returns a
    single dummy row instead: ~25 s and ~2 GB less at app startup. Only affects this process, only during load
    '''
    class _OneRow:
        def fetchnumpy(self):
            return {'user_id': np.zeros(1, np.int64), 'item_id': np.zeros(1, np.int64), 'day': np.zeros(1, np.int64)}

    class _NoHistoryDuckdb:
        @staticmethod
        def sql(query):
            return _OneRow()

    real = two_tower_model.duckdb
    two_tower_model.duckdb = _NoHistoryDuckdb
    try:
        yield
    finally:
        two_tower_model.duckdb = real


def load_two_tower(path, device='cpu'):
    '''the original TwoTowerRetrieval.load, without the real purchase history (user_history unusable, embed_user works)'''
    with _no_purchase_history():
        return TwoTowerRetrieval.load(path, device=device)


def ordered_items(history):
    '''the user's purchases in the order the two tower stores them: by day, then item id (oldest first)'''
    return history.sort_values(['t_dat', 'item_id'])['item_id'].to_numpy()


@torch.no_grad()
def embed_user(model, cat_codes, item_ids):
    '''
    user embedding for a user given by attributes + purchases, same math as user_features -> user_forward.
    model: loaded TwoTowerRetrieval in eval mode (its tx history buffers are not used)
    cat_codes: {user cat col: code}, every col in model.user_embs
    item_ids: purchases oldest first (see ordered_items); only the last model.max_hist count, like training
    returns: (256,) float32 numpy, L2 normalized
    '''
    model.eval()
    device = model.item_cat.device
    embs = [emb(torch.tensor([cat_codes[col]], device=device)) for col, emb in model.user_embs.items()]

    hist = torch.tensor(np.asarray(item_ids, dtype=np.int64)[-model.max_hist:], device=device)
    if len(hist) == 0:
        # no history: training zeroes the pooled vector, then projects it
        pooled = torch.zeros(1, model.attention.embed_dim, device=device)
    else:
        h = model.item_features(hist).unsqueeze(0) # (1, L, D), no padding needed for one user
        out, _ = model.attention(h, h, h, need_weights=False)
        pooled = out.mean(1) # (1, D)
    feats = torch.cat(embs + [model.hist_proj(pooled)], dim=1)
    return model.user_forward(feats)[0].float().cpu().numpy()


def two_tower_candidates(model, item_emb, cat_codes, history, k=K_SOURCE):
    '''top k items by cosine similarity, (1, k) ids int32 + scores float32, like TwoTowerRetrieval.predict'''
    user = embed_user(model, cat_codes, ordered_items(history))
    sim = item_emb @ user # (N_items,)
    top = np.argsort(-sim, kind='stable')[:k]
    return top[None].astype(np.int32), sim[top][None].astype(np.float32)


# ======================= REPURCHASE =======================

def repurchase_from_history(history, cutoff, k=K_SOURCE, half_life_days=REPURCHASE_HALF_LIFE):
    '''
    RepurchaseModel.predict for one user from a DataFrame: score per item = sum of 0.5 ** (days before cutoff /
    half life) over their purchases, best first, ties by item id. (1, k) ids int32 padded -1, scores float32 padded 0
    '''
    ids = np.full((1, k), PAD, dtype=np.int32)
    scores = np.zeros((1, k), dtype=np.float32)
    h = history[pd.to_datetime(history['t_dat']) < pd.Timestamp(cutoff)]
    if len(h):
        age = (pd.Timestamp(cutoff) - pd.to_datetime(h['t_dat'])).dt.days.to_numpy()
        w = pd.Series(np.power(0.5, age / float(half_life_days)), index=h['item_id'].to_numpy())
        s = w.groupby(level=0).sum()
        s = s.iloc[np.lexsort((s.index.to_numpy(), -s.to_numpy()))][:k]
        ids[0, :len(s)] = s.index.to_numpy()
        scores[0, :len(s)] = s.to_numpy()
    return ids, scores


# ======================= FUSION + FLATTEN =======================

def _pipeline(n_items, k=K):
    '''an original RetrievalPipeline with only what merge() reads (k, weights, n_items), no models loaded'''
    pipe = RetrievalPipeline.__new__(RetrievalPipeline)
    pipe.k, pipe.weights, pipe.n_items = k, dict(FUSION_WEIGHTS), n_items
    return pipe


def fuse(user_id, sources, n_items, k=K):
    '''
    sources: {two_tower|popularity|repurchase: (ids (1, k), scores (1, k))} -> the original merge output.
    k: candidates kept by fused score (400 like training; larger keeps more of the union)
    '''
    return _pipeline(n_items, k).merge(np.array([user_id], dtype=np.int64), sources)


def flatten(merged, n_items):
    '''the original Candidates.flat on the merged arrays, no labels (all 0)'''
    c = Candidates.__new__(Candidates)
    c.arrays, c.user_ids, c.n_items = merged, merged['user_ids'], n_items
    c.bought_keys = np.array([], dtype=np.int64)
    return c.flat()
