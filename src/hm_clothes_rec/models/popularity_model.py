'''
Popularity baseline / candidate source: recommend the items that sold most in the days before the target split.

Same interface as TwoTowerRetrieval.predict, so it plugs into the ranker's candidate step the same way:
    pop = PopularityModel().fit('train_rank')   # last 28 days, 7 day half life (best on train_rank, see __main__)
    item_ids, scores = pop.predict(user_ids, k=100)  # (n_users, k), row i = user_ids[i], best first
'''

from datetime import timedelta

import duckdb
import numpy as np

from hm_clothes_rec.retrieve_clean.splits import INTERACTIONS, SPLITS


class PopularityModel:
    def __init__(self, window_days=28, half_life_days=7):
        '''
        window_days: only purchases in the last window_days before the target split count
        half_life_days: None = every purchase in the window counts 1. a number = a purchase that many days
                        before the cutoff counts 0.5, so newer sales weigh more (trends move fast at H&M)
        '''
        self.window_days = window_days
        self.half_life_days = half_life_days

    def fit(self, target):
        '''
        target: split being predicted ('train_rank' or 'test'). only purchases strictly before its first day are used,
                so nothing from the target week leaks in
        sets item_ids (N,) int32 best first and scores (N,) float32, for every item sold in the window
        '''
        cutoff = SPLITS[target][0] # first day of the target split
        start = cutoff - timedelta(days=self.window_days) # the start of the popularity baseline data

        # weight per purchase: 1, or 0.5 ** (days before cutoff / half life)
        if self.half_life_days is None:
            weight = '1.0'
        else:
            weight = f"pow(0.5, (DATE '{cutoff}' - t_dat) / {float(self.half_life_days)})"

        rows = duckdb.sql(f'''
            SELECT item_id, SUM({weight}) AS score
            FROM read_parquet('{INTERACTIONS}')
            WHERE t_dat >= DATE '{start}' AND t_dat < DATE '{cutoff}'
            GROUP BY item_id
            ORDER BY score DESC, item_id   -- item_id breaks ties so the order is the same every run
        ''').fetchnumpy()

        self.target, self.cutoff = target, cutoff
        self.item_ids = rows['item_id'].astype(np.int32)
        self.scores = rows['score'].astype(np.float32)
        return self

    def top(self, k=12):
        '''the k most popular items, (k,) item ids + scores, best first'''
        return self.item_ids[:k], self.scores[:k]

    def predict(self, user_ids, k=100):
        '''
        same list for every user, returned in the two tower's (n_users, k) layout.
        broadcast views, so 1.4M users costs no extra memory; np.array(...) them if you need to write into them
        '''
        ids, scores = self.top(k)
        n = len(user_ids)
        return np.broadcast_to(ids, (n, len(ids))), np.broadcast_to(scores, (n, len(scores)))


if __name__ == '__main__':
    from hm_clothes_rec.evaluate import evaluate, load_truth

    truth = load_truth('train_rank')
    for window, half_life in [(7, None), (28, None), (28, 7)]:
        pop = PopularityModel(window, half_life).fit('train_rank')
        ids = pop.top(100)[0].tolist()
        results = evaluate({u: ids for u in truth}, truth)
        print(f'window {window:>2}d half life {half_life} | ' + ' | '.join(f'{m} {v:.4f}' for m, v in results.items()))
