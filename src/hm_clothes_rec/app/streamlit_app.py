'''
Pick-your-carts demo: a new user picks 5 of 50 clothes per round; each round's picks become a cart (purchase
history) and the trained pipeline recommends the next 50 from all carts so far. 10 rounds, then the final 50.

    uv run streamlit run src/hm_clothes_rec/app/streamlit_app.py

needs data/app/ (uv run python -m hm_clothes_rec.app.build_assets) and the trained models in models/
'''

import secrets

import numpy as np
import streamlit as st

from hm_clothes_rec.app.recommender import CART_SIZE, N_ROUNDS, N_SHOW, LiveRecommender

N_COLS = 5 # 50 items -> 10 rows of 5

st.set_page_config(page_title='Pick your style', layout='wide')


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
