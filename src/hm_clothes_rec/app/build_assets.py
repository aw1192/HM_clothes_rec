'''
Precompute everything the live app needs at the serve cutoff (2020-09-23), so the app never scans the 31M
transactions. Run once (and again only if data/indexed changes):

    uv run python -m hm_clothes_rec.app.build_assets

writes data/app/:
    item_feats.parquet   the original FeatureBuilder's item table at the serve cutoff (ranker item features)
    popularity.parquet   the original PopularityModel at the serve cutoff: every item sold in its window, best first
    catalog.parquet      item_id, article_id, names, section (index_group_name), image path, has_image
    defaults.json        most common user attributes, median days between shopping days, serve cutoff
'''

import json
import time

import duckdb
import pandas as pd

from hm_clothes_rec.app.serve_target import SERVE, SERVE_CUTOFF, register_serve_target
from hm_clothes_rec.models.popularity_model import PopularityModel
from hm_clothes_rec.paths import CLEANED_DIR, DATA_DIR, IMG_DIR, INDEXED_DIR, ROOT
from hm_clothes_rec.ranker.features import FeatureBuilder
from hm_clothes_rec.retrieve_clean.splits import INTERACTIONS

APP_DIR = DATA_DIR / 'app'
USER_CAT_COLS_TWO_TOWER = ['club_member_status', 'fashion_news_frequency', 'postal_code', 'age_bucket'] # user_emb_lookup.json


def build_item_feats():
    fb = FeatureBuilder(SERVE, user_ids=[]) # original builder; no users -> only the item tables matter
    df = fb.con.sql('SELECT * FROM item_feats ORDER BY item_id').df()
    fb.close()
    return df


def build_popularity():
    # every item sold in the window, best first: the app takes each section's own top items from it
    pop = PopularityModel().fit(SERVE)
    return pd.DataFrame({'item_id': pop.item_ids, 'score': pop.scores})


def build_catalog():
    return duckdb.sql(f'''
        SELECT i.item_id, i.article_id, c.prod_name, c.product_type_name, c.product_group_name,
               c.colour_group_name, c.index_group_name, c.detail_desc, a.has_image,
               '{IMG_DIR.relative_to(ROOT)}/' || substr(i.article_id, 1, 3) || '/' || i.article_id || '.webp' AS image
        FROM read_parquet('{INDEXED_DIR / 'item_ids.parquet'}') i
        JOIN read_parquet('{CLEANED_DIR / 'articles_clean.parquet'}') c USING (article_id)
        JOIN read_parquet('{INDEXED_DIR / 'articles_indexed.parquet'}') a USING (item_id)
        ORDER BY i.item_id
    ''').df()


def build_defaults():
    customers = INDEXED_DIR / 'customers_indexed.parquet'
    modes = {col: int(duckdb.sql(f"SELECT {col} FROM '{customers}' GROUP BY 1 ORDER BY COUNT(*) DESC, 1 LIMIT 1").fetchall()[0][0])
             for col in USER_CAT_COLS_TWO_TOWER}
    # median days between a customer's consecutive shopping days
    gap = duckdb.sql(f'''
        WITH days AS (SELECT DISTINCT user_id, t_dat FROM read_parquet('{INTERACTIONS}')),
             gaps AS (SELECT t_dat - lag(t_dat) OVER (PARTITION BY user_id ORDER BY t_dat) AS gap FROM days)
        SELECT median(gap) FROM gaps WHERE gap IS NOT NULL
    ''').fetchall()[0][0]
    return {'user_cats': modes, 'cart_gap_days': int(round(gap)), 'serve_cutoff': str(SERVE_CUTOFF)}


def main():
    register_serve_target()
    APP_DIR.mkdir(parents=True, exist_ok=True)
    for name, build in [('item_feats.parquet', build_item_feats), ('popularity.parquet', build_popularity),
                        ('catalog.parquet', build_catalog)]:
        t = time.time()
        df = build()
        df.to_parquet(APP_DIR / name, index=False)
        print(f'{name:20} {df.shape} in {time.time() - t:.0f}s')
    t = time.time()
    defaults = build_defaults()
    (APP_DIR / 'defaults.json').write_text(json.dumps(defaults, indent=2))
    print(f'defaults.json        {defaults} in {time.time() - t:.0f}s')


if __name__ == '__main__':
    main()
