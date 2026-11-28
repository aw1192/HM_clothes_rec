import numpy as np

from hm_clothes_rec.retrieve_clean.splits import load_split


def load_truth(split):
    '''user_id -> set of item_ids they bought during the split (the integer ids from data/indexed).'''
    rows = load_split(split).aggregate(
        'user_id, list(DISTINCT item_id) AS items', 'user_id'
    ).fetchall()
    return {customer: set(items) for customer, items in rows}


def _ranked(items):
    # a repeated item must not earn credit twice, so keep its first position
    return list(dict.fromkeys(items))


def recall_at_k(ranked, actual, k):
    return len(set(ranked[:k]) & actual) / len(actual)


def average_precision_at_k(ranked, actual, k=12):
    hits = 0
    score = 0.0
    for position, item in enumerate(ranked[:k], start=1):
        if item in actual:
            hits += 1
            score += hits / position
    return score / min(len(actual), k)


def evaluate(predictions, truth, ks=(12, 50, 100)):
    '''
    Score ranked predictions against what customers really bought.

    predictions: user_id -> list of item_ids, best first
    truth: output of load_truth

    Averages over every customer in truth. A customer with no prediction
    scores 0, so a model can't raise its score by skipping hard customers.
    '''
    recall_totals = dict.fromkeys(ks, 0.0)
    map_total = 0.0

    for customer, actual in truth.items():
        ranked = _ranked(predictions.get(customer, []))
        map_total += average_precision_at_k(ranked, actual, 12)
        for k in ks:
            recall_totals[k] += recall_at_k(ranked, actual, k)

    n = len(truth)
    results = {'map@12': map_total / n}
    results.update({f'recall@{k}': total / n for k, total in recall_totals.items()})
    return results


def candidate_recall(sources, user_ids, truth):
    '''
    Recall of the union of several candidate sources, the most the ranker can ever get right.

    sources: list of item id arrays, each (n_users, k_i), row i = user_ids[i]. -1 = empty slot (repurchase padding)
    user_ids: (n_users,) the users the rows belong to
    truth: output of load_truth. users missing from user_ids count as 0 recall, like evaluate
    returns: {'recall': mean per user |candidates ∩ bought| / |bought|, 'avg_candidates': mean distinct candidates per user}
    '''
    user_ids = np.asarray(user_ids, dtype=np.int64)
    cands = np.concatenate([np.asarray(s, dtype=np.int64) for s in sources], axis=1) # (n_users, sum k_i)

    # distinct candidates per row: sort, then drop repeats and padding
    cands = np.sort(cands, axis=1)
    keep = np.ones_like(cands, dtype=bool)
    keep[:, 1:] = cands[:, 1:] != cands[:, :-1]
    keep &= cands >= 0

    # one int per (user, item) so membership is a single isin
    n_items = int(max(cands.max(), max(max(s) for s in truth.values()))) + 1
    cand_keys = (user_ids[:, None] * n_items + cands)[keep]
    truth_users = np.fromiter((u for u, items in truth.items() for _ in items), dtype=np.int64)
    truth_items = np.fromiter((i for items in truth.values() for i in items), dtype=np.int64)
    hit = np.isin(truth_users * n_items + truth_items, cand_keys)

    # per user recall, averaged over every user in truth
    n_bought = np.bincount(np.searchsorted(np.unique(truth_users), truth_users))
    n_hit = np.bincount(np.searchsorted(np.unique(truth_users), truth_users), weights=hit)
    return {'recall': float((n_hit / n_bought).mean()), 'avg_candidates': float(keep.sum(1).mean())}
