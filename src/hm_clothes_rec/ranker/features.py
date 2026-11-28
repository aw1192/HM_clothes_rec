'''
Ranker dataset: one row per (user, retrieval candidate) with a label and features.

Every aggregate is computed from load_history(target), i.e. only purchases strictly before the target week,
so the label week never leaks into the features:
    rows for 'train_rank' -> features from everything before train_rank (all of train_retrieval)
    rows for 'test'       -> features from everything before test (train_retrieval + train_rank)

    fb = FeatureBuilder('train_rank')
    df = fb.frame(cands)   # cands: output of flat_candidates (optionally negative sampled), see below

feature groups (column prefixes):
    retrieval   score, cand_rank, n_sources, {source}_score, {source}_rank   (from data/candidates/{target}.npz)
    u_          user activity before the cutoff
    i_          item sales / trend before the cutoff
    ui_         this user with this item: bought it before, share of their purchases in its type / colour / ...
    categorical integer codes from data/indexed, passed to LightGBM as categorical_feature
'''

from datetime import timedelta

import duckdb
import numpy as np
import pandas as pd

from hm_clothes_rec.paths import CANDIDATES_DIR, INDEXED_DIR, SPLITS_DIR
from hm_clothes_rec.retrieve_clean.splits import INTERACTIONS, SPLITS

SOURCES = ('two_tower', 'popularity', 'repurchase')
RETRIEVAL_COLS = ['score', 'cand_rank', 'n_sources'] + [f'{s}_{c}' for s in SOURCES for c in ('score', 'rank')]

USER_CAT_COLS = ['age_bucket', 'club_member_status', 'fashion_news_frequency']
ITEM_CAT_COLS = ['product_type_name', 'product_group_name', 'graphical_appearance_name', 'colour_group_name',
                 'perceived_colour_value_name', 'perceived_colour_master_name', 'department_name', 'index_name',
                 'index_group_name', 'section_name', 'garment_group_name']
CAT_COLS = USER_CAT_COLS + ITEM_CAT_COLS

USER_COLS = ['u_n_purchases', 'u_n_7d', 'u_n_28d', 'u_n_unique_items', 'u_days_since_last', 'u_days_since_first',
             'u_mean_price', 'u_std_price', 'u_online_share']
ITEM_COLS = ['i_sales_7d', 'i_sales_14d', 'i_sales_28d', 'i_buyers_7d', 'i_buyers_28d', 'i_trend',
             'i_days_since_first', 'i_days_since_last', 'i_price', 'i_online_share', 'has_image']
# user x item: (column in articles_indexed, feature name) pairs for "share of the user's purchases in this item's ..."
SHARE_ATTRS = [('product_type_name', 'ui_type_share'), ('colour_group_name', 'ui_colour_share'),
               ('department_name', 'ui_dept_share'), ('section_name', 'ui_section_share'),
               ('garment_group_name', 'ui_garment_share'), ('index_name', 'ui_index_share')]
UI_COLS = ['ui_times_bought', 'ui_days_since_bought'] + [name for _, name in SHARE_ATTRS] + ['ui_price_ratio']

FEATURE_COLS = RETRIEVAL_COLS + USER_COLS + ITEM_COLS + UI_COLS + CAT_COLS


# ======================= CANDIDATES + LABELS =======================

class Candidates:
    '''
    data/candidates/{target}.npz kept as its compact (n_users, 400) arrays, flattened only for the rows asked for,
    so scoring 69k test users in chunks never holds all 28M flattened rows at once
    '''

    def __init__(self, target):
        with np.load(CANDIDATES_DIR / f'{target}.npz') as c:
            self.arrays = {name: c[name] for name in c.files}
        self.user_ids = self.arrays['user_ids']

        # label keys: 1 if the user bought the item during the target week
        bought = duckdb.sql(f"SELECT DISTINCT user_id, item_id FROM read_parquet('{SPLITS_DIR / f'{target}.parquet'}')").fetchnumpy()
        self.n_items = int(max(self.arrays['item_ids'].max(), bought['item_id'].max())) + 1
        self.bought_keys = np.sort(bought['user_id'].astype(np.int64) * self.n_items + bought['item_id'])

    def flat(self, lo=0, hi=None):
        '''
        users [lo, hi) (row positions in the npz) as one row per (user, candidate), padding dropped.
        returns a DataFrame sorted by user then cand_rank: user_id, item_id, label (int8), RETRIEVAL_COLS
        '''
        a = {name: arr[lo:hi] for name, arr in self.arrays.items()}
        ids = a['item_ids']
        valid = ids >= 0
        k = ids.shape[1]
        df = pd.DataFrame({
            'user_id': np.repeat(a['user_ids'], k)[valid.ravel()].astype(np.int64),
            'item_id': ids[valid].astype(np.int64),
            'score': a['score'][valid],
            'cand_rank': np.broadcast_to(np.arange(k, dtype=np.int16), ids.shape)[valid],
            'n_sources': a['n_sources'][valid],
            **{f'{s}_{col}': a[f'{s}_{col}'][valid] for s in SOURCES for col in ('score', 'rank')},
        })
        keys = df['user_id'].to_numpy() * self.n_items + df['item_id'].to_numpy()
        df['label'] = np.isin(keys, self.bought_keys, assume_unique=False).astype(np.int8)
        return df


def flat_candidates(target):
    '''every user of data/candidates/{target}.npz flattened, see Candidates.flat'''
    return Candidates(target).flat()


def sample_negatives(df, neg_per_user, seed=0):
    '''
    training rows only: drop users with no positive among their candidates (no signal for lambdarank),
    keep every positive and neg_per_user random negatives per user. keeps the user, cand_rank order
    '''
    has_pos = df.groupby('user_id')['label'].transform('max') == 1
    df = df[has_pos]
    rng = np.random.default_rng(seed)
    r = pd.Series(rng.random(len(df)), index=df.index)
    # random order among each user's negatives, keep the first neg_per_user
    neg_pos = r.where(df['label'] == 0).groupby(df['user_id']).rank(method='first')
    keep = (df['label'] == 1) | (neg_pos <= neg_per_user)
    return df[keep].reset_index(drop=True)


# ======================= FEATURES =======================

class FeatureBuilder:
    def __init__(self, target, user_ids=None, memory_limit='2GB'):
        '''
        target: 'train_rank' or 'test'. features use purchases strictly before its first day only
        user_ids: users whose rows will be built (default: everyone in data/candidates/{target}.npz).
                  user / user x item tables are only computed for them, which keeps this fast
        memory_limit: duckdb's cap (it defaults to 80% of RAM, which starves pandas on a small machine).
                      duckdb spills to disk past it instead of failing
        '''
        self.target = target
        self.cutoff = SPLITS[target][0]
        if user_ids is None:
            with np.load(CANDIDATES_DIR / f'{target}.npz') as c:
                user_ids = c['user_ids']
        self.con = duckdb.connect()
        self.con.sql(f"SET memory_limit = '{memory_limit}'")
        self.con.register('users', pd.DataFrame({'user_id': np.unique(np.asarray(user_ids, dtype=np.int64))}))
        self._build_tables()

    def _days(self, col):
        return f"(DATE '{self.cutoff}' - {col})"

    def _build_tables(self):
        con, cutoff = self.con, self.cutoff
        d7, d14, d28 = (cutoff - timedelta(days=n) for n in (7, 14, 28))

        # all history before the cutoff, and the part of it that belongs to the users we build rows for
        con.sql(f'''CREATE VIEW hist AS SELECT * FROM read_parquet('{INTERACTIONS}') WHERE t_dat < DATE '{cutoff}' ''')
        con.sql('CREATE TABLE uhist AS SELECT * FROM hist WHERE user_id IN (SELECT user_id FROM users)')
        con.sql(f"CREATE VIEW articles AS SELECT * FROM read_parquet('{INDEXED_DIR / 'articles_indexed.parquet'}')")

        # USER: activity before the cutoff + categorical attributes
        con.sql(f'''
            CREATE TABLE user_feats AS
            SELECT h.user_id,
                   COUNT(*)                                       AS u_n_purchases,
                   COUNT(*) FILTER (WHERE t_dat >= DATE '{d7}')   AS u_n_7d,
                   COUNT(*) FILTER (WHERE t_dat >= DATE '{d28}')  AS u_n_28d,
                   COUNT(DISTINCT item_id)                        AS u_n_unique_items,
                   {self._days('MAX(t_dat)')}                     AS u_days_since_last,
                   {self._days('MIN(t_dat)')}                     AS u_days_since_first,
                   AVG(price)                                     AS u_mean_price,
                   STDDEV_SAMP(price)                             AS u_std_price,
                   AVG((sales_channel_id = 2)::DOUBLE)            AS u_online_share
            FROM uhist h GROUP BY h.user_id
        ''')
        con.sql(f'''
            CREATE TABLE user_cats AS
            SELECT user_id, {', '.join(USER_CAT_COLS)}
            FROM read_parquet('{INDEXED_DIR / 'customers_indexed.parquet'}')
            WHERE user_id IN (SELECT user_id FROM users)
        ''')

        # ITEM: sales and trend before the cutoff (over every user, popularity needs the whole catalog's sales)
        con.sql(f'''
            CREATE TABLE item_sales AS
            SELECT item_id,
                   COUNT(*) FILTER (WHERE t_dat >= DATE '{d7}')                  AS i_sales_7d,
                   COUNT(*) FILTER (WHERE t_dat >= DATE '{d14}')                 AS i_sales_14d,
                   COUNT(*) FILTER (WHERE t_dat >= DATE '{d28}')                 AS i_sales_28d,
                   COUNT(DISTINCT user_id) FILTER (WHERE t_dat >= DATE '{d7}')   AS i_buyers_7d,
                   COUNT(DISTINCT user_id) FILTER (WHERE t_dat >= DATE '{d28}')  AS i_buyers_28d,
                   {self._days('MIN(t_dat)')}                                    AS i_days_since_first,
                   {self._days('MAX(t_dat)')}                                    AS i_days_since_last,
                   MEDIAN(price) FILTER (WHERE t_dat >= DATE '{d28}')            AS i_price_28d,
                   AVG((sales_channel_id = 2)::DOUBLE) FILTER (WHERE t_dat >= DATE '{d28}') AS i_online_share
            FROM hist GROUP BY item_id
        ''')
        # every article gets a row; never sold before the cutoff -> 0 sales, NaN recency.
        # price falls back to the article's train_retrieval median price
        con.sql(f'''
            CREATE TABLE item_feats AS
            SELECT a.item_id,
                   COALESCE(s.i_sales_7d, 0)   AS i_sales_7d,
                   COALESCE(s.i_sales_14d, 0)  AS i_sales_14d,
                   COALESCE(s.i_sales_28d, 0)  AS i_sales_28d,
                   COALESCE(s.i_buyers_7d, 0)  AS i_buyers_7d,
                   COALESCE(s.i_buyers_28d, 0) AS i_buyers_28d,
                   -- > 1: last week sold more than an average week of the last 4 (rising)
                   COALESCE(s.i_sales_7d, 0) / (COALESCE(s.i_sales_28d, 0) / 4.0 + 1) AS i_trend,
                   s.i_days_since_first, s.i_days_since_last,
                   COALESCE(s.i_price_28d, a.median_price) AS i_price,
                   s.i_online_share,
                   a.has_image,
                   {', '.join(f'a.{c}' for c in ITEM_CAT_COLS)}
            FROM articles a LEFT JOIN item_sales s USING (item_id)
        ''')

        # USER x ITEM: the user's own history with this exact item
        con.sql(f'''
            CREATE TABLE ui_item AS
            SELECT user_id, item_id, COUNT(*) AS ui_times_bought, {self._days('MAX(t_dat)')} AS ui_days_since_bought
            FROM uhist GROUP BY user_id, item_id
        ''')
        # USER x ATTRIBUTE: share of the user's purchases with each value of an article attribute
        for attr, name in SHARE_ATTRS:
            con.sql(f'''
                CREATE TABLE share_{attr} AS
                SELECT h.user_id, a.{attr}, COUNT(*)::DOUBLE / SUM(COUNT(*)) OVER (PARTITION BY h.user_id) AS {name}
                FROM uhist h JOIN articles a USING (item_id)
                GROUP BY h.user_id, a.{attr}
            ''')

    def frame(self, cands):
        '''
        cands: DataFrame with user_id, item_id, label, RETRIEVAL_COLS (from flat_candidates / sample_negatives)
        returns the same rows with every feature joined on, sorted by user_id then cand_rank (LightGBM groups need
        each user's rows together). numeric features float32, categorical codes int32 (missing -> 0 = UNKNOWN)
        '''
        self.con.register('cands', cands)
        share_joins = '\n'.join(
            f'LEFT JOIN share_{attr} USING (user_id, {attr})' for attr, _ in SHARE_ATTRS
        )
        df = self.con.sql(f'''
            SELECT c.*,
                   {', '.join(USER_COLS)},
                   {', '.join(USER_CAT_COLS)},
                   {', '.join(f'i.{col}' for col in ITEM_COLS)},
                   {', '.join(f'i.{col}' for col in ITEM_CAT_COLS)},
                   COALESCE(ui_times_bought, 0) AS ui_times_bought,
                   ui_days_since_bought,
                   {', '.join(f'COALESCE({name}, 0) AS {name}' for _, name in SHARE_ATTRS)},
                   i.i_price / NULLIF(u_mean_price, 0) AS ui_price_ratio
            FROM cands c
            JOIN item_feats i USING (item_id)
            LEFT JOIN user_feats USING (user_id)
            LEFT JOIN user_cats USING (user_id)
            LEFT JOIN ui_item USING (user_id, item_id)
            {share_joins}
            ORDER BY c.user_id, c.cand_rank
        ''').df()
        self.con.unregister('cands')

        for col in CAT_COLS:
            df[col] = df[col].fillna(0).astype(np.int32)
        num_cols = [c for c in FEATURE_COLS if c not in CAT_COLS]
        df[num_cols] = df[num_cols].astype(np.float32)
        return df

    def close(self):
        self.con.close()
