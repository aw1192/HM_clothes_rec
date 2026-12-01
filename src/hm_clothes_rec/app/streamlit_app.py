'''
Pick-your-carts demo: a new user picks 5 of 50 clothes per round; each round's picks become a cart (purchase
history) and the trained pipeline recommends the next 50 from all carts so far. 10 rounds, then the final 50.

    uv run streamlit run src/hm_clothes_rec/app/streamlit_app.py

needs data/app/ (uv run python -m hm_clothes_rec.app.build_assets) and the trained models in models/

Streamlit Community Cloud: the repo has no data or models, so on first start fetch_assets() downloads them from
the Hugging Face dataset named in the app's secrets (HF_REPO = "user/repo", HF_TOKEN = "hf_..." if private),
laid out like data/app_data/, and unpacks the images. Locally the files already exist and it does nothing.
'''

import secrets
import sys
import tarfile
from pathlib import Path

import numpy as np
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[2])) # src/, so hm_clothes_rec imports without installing it

from hm_clothes_rec.paths import ROOT  # noqa: E402

N_COLS = 5 # 50 items -> 10 rows of 5

# every file the app reads, paths from the repo root (= the Hugging Face dataset's layout)
ASSETS = ['models/two_tower.pt', 'models/two_tower_item_emb.npy', 'models/ranker.txt', 'models/ranker_meta.json',
          'data/app/catalog.parquet', 'data/app/defaults.json', 'data/app/item_feats.parquet',
          'data/app/popularity.parquet', 'data/indexed/articles_indexed.parquet', 'data/indexed/clip_item_emb.npy',
          'data/indexed/customers_indexed.parquet', 'data/indexed/item_emb_lookup.json',
          'data/indexed/user_emb_lookup.json', 'data/indexed/transactions_indexed.parquet']
IMAGES = ROOT / 'data' / 'cleaned' / 'images'
IMAGES_TAR = 'data/cleaned/images.tar'

st.set_page_config(page_title='Pick your style', layout='wide')


@st.cache_resource(show_spinner='First start: downloading the models and images (a few minutes)...')
def fetch_assets():
    '''downloads whatever is missing from the HF_REPO dataset into the repo root; nothing to do when all is here'''
    patterns = [p for p in ASSETS if not (ROOT / p).exists()] + ([] if IMAGES.exists() else [IMAGES_TAR])
    if not patterns:
        return
    from huggingface_hub import snapshot_download
    snapshot_download(repo_id=st.secrets['HF_REPO'], repo_type='dataset', token=st.secrets.get('HF_TOKEN'),
                      local_dir=ROOT, allow_patterns=patterns)
    tar = ROOT / IMAGES_TAR
    if not IMAGES.exists():
        # unpack next to it, then rename: images/ only appears once complete, so a cut off start redoes it
        tmp = IMAGES.parent / '_unpacking'
        with tarfile.open(tar) as t:
            t.extractall(tmp, filter='data')
        (tmp / 'images').rename(IMAGES)
        tmp.rmdir()
    tar.unlink(missing_ok=True)


fetch_assets()

# after the download: importing the recommender already reads data/indexed (splits.py's date range)
from hm_clothes_rec.app.recommender import CART_SIZE, N_ROUNDS, N_SHOW, LiveRecommender  # noqa: E402


@st.cache_resource(show_spinner='Loading the models...')
def get_recommender():
    return LiveRecommender.load()


rec = get_recommender()
ss = st.session_state


def recommend(carts):
    rng = np.random.default_rng([ss.seed, len(carts)])
    return rec.recommend(carts, rng=rng).to_dict('records')


def reset():
    ss.seed = secrets.randbits(32)
    ss.carts = []
    ss.shown = recommend([])


def pick_key(item_id):
    return f'pick_{len(ss.carts)}_{item_id}'


def selected():
    return [it['item_id'] for it in ss.shown if ss.get(pick_key(it['item_id']))]


def add_cart():
    cart = selected()
    if len(cart) != CART_SIZE:
        return
    ss.carts.append(cart)
    ss.shown = recommend(ss.carts) # after cart 10 these are the final picks


def grid(items, pickable):
    n_sel = len(selected()) if pickable else 0
    for start in range(0, len(items), N_COLS):
        cols = st.columns(N_COLS)
        for col, it in zip(cols, items[start:start + N_COLS]):
            with col:
                st.image(it['image'], width='stretch')
                st.markdown(f"**{it['prod_name']}**  \n{it['colour_group_name']} · {it['product_type_name']}  \n"
                            f"{it['index_group_name']}")
                st.caption(it['why'])
                if pickable:
                    key = pick_key(it['item_id'])
                    full = n_sel >= CART_SIZE and not ss.get(key)
                    st.checkbox('Pick', key=key, disabled=full)


if 'seed' not in ss:
    reset()

# ---- sidebar: the carts so far ----
with st.sidebar:
    st.header('Your carts')
    if not ss.carts:
        st.caption('Nothing yet: pick 5 items to fill your first cart.')
    catalog = rec.catalog
    for n, cart in enumerate(reversed(ss.carts)):
        st.markdown(f'**Cart {len(ss.carts) - n}**')
        st.image([catalog.at[i, 'image'] for i in cart], width=52)
    st.button('Start over', on_click=reset)

# ---- main ----
done = len(ss.carts) >= N_ROUNDS
if done:
    st.title('Your final picks')
    st.caption(f'The {N_SHOW} items the recommender picked for you after {N_ROUNDS} carts.')
    grid(ss.shown, pickable=False)
    st.button('Start over', on_click=reset, type='primary', key='restart_main')
else:
    round_no = len(ss.carts) + 1
    st.title('Pick your style')
    st.progress(len(ss.carts) / N_ROUNDS, text=f'Round {round_no} of {N_ROUNDS}')
    if round_no == 1:
        st.caption('A first look at what is popular right now. Pick the 5 you like most.')
    else:
        st.caption('Picked for you from your carts so far. Pick the 5 you like most.')

    n_sel = len(selected())
    st.button(f'Add to cart ({n_sel}/{CART_SIZE})', on_click=add_cart, disabled=n_sel != CART_SIZE,
              type='primary', key='add_top')
    grid(ss.shown, pickable=True)
    st.button(f'Add to cart ({n_sel}/{CART_SIZE})', on_click=add_cart, disabled=n_sel != CART_SIZE,
              type='primary', key='add_bottom')
