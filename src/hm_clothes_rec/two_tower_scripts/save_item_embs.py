'''
Embed the whole catalog once with the trained two tower weights and save it next to them,
so inference only has to compute user embeddings:

    item_emb = np.load(MODEL_DIR / 'two_tower_item_emb.npy')
    item_ids, scores = model.predict(user_ids, cutoff_day, k=300, item_emb=item_emb)

rerun this whenever the two tower is retrained, the embeddings belong to one set of weights.

usage: uv run python -m hm_clothes_rec.two_tower_scripts.save_item_embs [--name two_tower]
'''

import argparse

import numpy as np

from hm_clothes_rec.models.two_tower_model import TwoTowerRetrieval
from hm_clothes_rec.paths import ROOT

MODEL_DIR = ROOT / 'models'


def save_item_embs(name='two_tower'):
    '''
    loads models/{name}.pt, writes models/{name}_item_emb.npy: (N_items, 256) float32, row = item_id, L2 normalized
    '''
    weights = MODEL_DIR / f'{name}.pt'
    out = MODEL_DIR / f'{name}_item_emb.npy'

    model = TwoTowerRetrieval.load(weights) # gpu if available, eval mode
    item_emb = model.all_item_embs().cpu().numpy().astype(np.float32)

    np.save(out, item_emb)
    print(f'{weights.name} -> {out} {item_emb.shape}')
    return out


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Save the two tower item embeddings for inference.')
    parser.add_argument('--name', default='two_tower', help='weights file in models/ without .pt, e.g. two_tower_test')
    save_item_embs(parser.parse_args().name)
