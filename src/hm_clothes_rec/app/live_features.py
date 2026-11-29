'''
Ranker features for a live user, with the exact definitions of the original ranker/features.py.

LiveFeatureBuilder subclasses the original FeatureBuilder and keeps its frame() (the feature join + dtypes) and
_days() unchanged. What differs is where the tables come from:
    item tables (item_feats, articles)   precomputed once at the cutoff by the original FeatureBuilder
                                         (build_assets.py -> data/app/item_feats.parquet), loaded here
    user tables (uhist, user_cats, user_feats, ui_item, share_*)
                                         rebuilt per request by set_user() from a given history DataFrame and
                                         attributes, with the same SQL as the user part of the original
                                         FeatureBuilder._build_tables (copied; checks.py verifies equality)
'''

from datetime import timedelta

import duckdb
import pandas as pd

from hm_clothes_rec.paths import INDEXED_DIR
from hm_clothes_rec.ranker.features import SHARE_ATTRS, USER_CAT_COLS, FeatureBuilder

USER_TABLES = ['uhist', 'user_cats', 'user_feats', 'ui_item'] + [f'share_{attr}' for attr, _ in SHARE_ATTRS]


class LiveFeatureBuilder(FeatureBuilder):
    def __init__(self, cutoff, item_feats, target='serve', memory_limit='1GB'):
        '''
        cutoff: date the features are computed for (only history before it counts)
        item_feats: the original FeatureBuilder's item_feats table at this cutoff, as a DataFrame or parquet path
        '''
        # the original __init__ queries parquet for real users, so it is not called
        self.target, self.cutoff = target, cutoff
        self.con = duckdb.connect()
        self.con.sql(f"SET memory_limit = '{memory_limit}'")
        self.con.sql(f"CREATE VIEW articles AS SELECT * FROM read_parquet('{INDEXED_DIR / 'articles_indexed.parquet'}')")
        if not isinstance(item_feats, pd.DataFrame):
            item_feats = pd.read_parquet(item_feats)
        self.con.register('item_feats_df', item_feats)
        self.con.sql('CREATE TABLE item_feats AS SELECT * FROM item_feats_df')
        self.con.unregister('item_feats_df')

    def set_user(self, history, user_cats):
        '''
        history: purchases before the cutoff, columns user_id, item_id, t_dat, price, sales_channel_id (any users)
        user_cats: DataFrame user_id + USER_CAT_COLS codes, one row per user
        replaces the user tables; frame() then builds rows for these users
        '''
        con = self.con
        d7, d28 = (self.cutoff - timedelta(days=n) for n in (7, 28))
        for t in USER_TABLES:
            con.sql(f'DROP TABLE IF EXISTS {t}')

        # same columns / types as transactions_indexed; t_dat must be a DATE so date - date = whole days
        history = history.assign(t_dat=pd.to_datetime(history['t_dat']))
        con.register('history_df', history)
        con.sql(f'''
            CREATE TABLE uhist AS
            SELECT user_id::BIGINT AS user_id, item_id::BIGINT AS item_id, t_dat::DATE AS t_dat,
                   price::DOUBLE AS price, sales_channel_id::BIGINT AS sales_channel_id
            FROM history_df WHERE t_dat::DATE < DATE '{self.cutoff}'
        ''')
        con.unregister('history_df')
        con.register('user_cats_df', user_cats[['user_id'] + USER_CAT_COLS])
        con.sql('CREATE TABLE user_cats AS SELECT * FROM user_cats_df')
        con.unregister('user_cats_df')

        # ---- same SQL as the user part of the original FeatureBuilder._build_tables ----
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
            CREATE TABLE ui_item AS
            SELECT user_id, item_id, COUNT(*) AS ui_times_bought, {self._days('MAX(t_dat)')} AS ui_days_since_bought
            FROM uhist GROUP BY user_id, item_id
        ''')
        for attr, name in SHARE_ATTRS:
            con.sql(f'''
                CREATE TABLE share_{attr} AS
                SELECT h.user_id, a.{attr}, COUNT(*)::DOUBLE / SUM(COUNT(*)) OVER (PARTITION BY h.user_id) AS {name}
                FROM uhist h JOIN articles a USING (item_id)
                GROUP BY h.user_id, a.{attr}
            ''')
