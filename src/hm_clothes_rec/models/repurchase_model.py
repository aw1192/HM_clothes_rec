'''
Repurchase candidate source: recommend each user the items they bought themselves before the target split,
ranked by a recency weighted purchase count (bought often and recently = first).

Same interface as TwoTowerRetrieval.predict / PopularityModel.predict:
    rep = RepurchaseModel().fit('train_rank')
    item_ids, scores = rep.predict(user_ids, k=50)  # (n_users, k), row i = user_ids[i], best first
users have different numbers of past items, so rows are padded at the end with item id -1 and score 0
'''

from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd

from hm_clothes_rec.retrieve_clean.splits import FIRST_DAY, INTERACTIONS, SPLITS

PAD = -1 # item id for empty slots


class RepurchaseModel:
    def __init__(self, window_days=None, half_life_days=30):
        '''
        window_days: only purchases in the last window_days before the target split count, None = all history
        half_life_days: a purchase that many days before the cutoff counts 0.5. None = every purchase counts 1
        '''
        self.window_days = window_days
        self.half_life_days = half_life_days

    def fit(self, target):
        '''
        target: split being predicted ('train_rank' or 'test'). only purchases strictly before its first day count
        define cutoffs and the start of the repurchase model training data. 
        '''
        self.target = target
        self.cutoff = SPLITS[target][0]
        self.start = FIRST_DAY if self.window_days is None else self.cutoff - timedelta(days=self.window_days)
        return self

    def predict(self, user_ids, k=50):
        '''
        user_ids: array (n_users,) of user ids
        returns (item_ids, scores) numpy arrays (n_users, k): int32 item ids padded with -1, float32 scores padded with 0
        '''
        user_ids = np.asarray(user_ids, dtype=np.int64)

        # same decaying weight function as the popularity model 
        if self.half_life_days is None:
            weight = '1.0'
        else:
            weight = f"pow(0.5, (DATE '{self.cutoff}' - t_dat) / {float(self.half_life_days)})"

        # semi join on the requested users so duckdb only aggregates their purchases
        users = pd.DataFrame({'user_id': user_ids})
        con = duckdb.connect()
        con.register('users', users) # registers the name users

        rows = con.sql(f'''
            WITH scored AS (
                -- ======== same weight scoring as popularity =======
                SELECT user_id, item_id, SUM({weight}) AS score 
                FROM read_parquet('{INTERACTIONS}')
                WHERE t_dat >= DATE '{self.start}' AND t_dat < DATE '{self.cutoff}'
                  AND user_id IN (SELECT user_id FROM users) -- filter with dates and user_ids
                GROUP BY user_id, item_id
            ) -- create a df where its user-item transactions in those dates only and with the sum of the item weights. 
            
            -- calculates the rank  by ordering by the score and item id per user id
            SELECT user_id, item_id, score,
                   row_number() OVER (PARTITION BY user_id ORDER BY score DESC, item_id) - 1 AS rank
            FROM scored
            QUALIFY rank < {k}
        ''').fetchnumpy()
        con.close()

        # scatter into (n_users, k): row = position of the user in user_ids, column = rank
        row_of = pd.Series(np.arange(len(user_ids)), index=user_ids)
        rows_idx = row_of.loc[rows['user_id']].to_numpy()
        item_ids = np.full((len(user_ids), k), PAD, dtype=np.int32)
        scores = np.zeros((len(user_ids), k), dtype=np.float32)
        item_ids[rows_idx, rows['rank']] = rows['item_id']
        scores[rows_idx, rows['rank']] = rows['score']
        return item_ids, scores


if __name__ == '__main__':
    from hm_clothes_rec.evaluate import evaluate, load_truth

    truth = load_truth('train_rank')
    users = np.fromiter(truth, dtype=np.int64)
    for window, half_life in [(None, None), (None, 30), (365, 30), (90, 30), (90, None)]:
        ids, _ = RepurchaseModel(window, half_life).fit('train_rank').predict(users, k=100)
        preds = {u: [i for i in row if i != PAD] for u, row in zip(users.tolist(), ids.tolist())}
        results = evaluate(preds, truth)
        print(f'window {window} half life {half_life} | ' + ' | '.join(f'{m} {v:.4f}' for m, v in results.items()))
