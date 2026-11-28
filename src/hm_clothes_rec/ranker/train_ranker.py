'''
Train the LightGBM lambdarank ranker on the train_rank week, early stop on held out train_rank users,
score MAP@12 on the test week against the fused retrieval order, and save everything.

needs data/candidates/{train_rank,test}.npz from models/retrieval.py

usage:
    uv run python -m hm_clothes_rec.ranker.train_ranker               # train + save, then score test
    uv run python -m hm_clothes_rec.ranker.train_ranker --train-only  # train + save only
    uv run python -m hm_clothes_rec.ranker.train_ranker --score-only  # score test with the saved models/ranker.txt

the weights are saved as soon as training ends. training and test scoring run as separate processes, so scoring
starts with all of training's memory released (and if it fails, rerun --score-only, no retraining)

writes:
    models/ranker.txt                LightGBM weights (best iteration)
    models/ranker_meta.json          feature order, categorical cols, params, settings
    results/ranker_metrics.json      val + test MAP@12 / recall@12, fused baseline
    results/ranker_importance.csv    feature importance (gain, split)
'''

import argparse
import json
import subprocess
import sys
import time

import lightgbm as lgb
import numpy as np
import pandas as pd

from hm_clothes_rec.evaluate import evaluate, load_truth
from hm_clothes_rec.paths import MODEL_DIR, ROOT
from hm_clothes_rec.ranker.features import CAT_COLS, FEATURE_COLS, Candidates, FeatureBuilder, sample_negatives

RESULTS_DIR = ROOT / 'results'
MODEL_PATH = MODEL_DIR / 'ranker.txt'
META_PATH = MODEL_DIR / 'ranker_meta.json'
METRICS_PATH = RESULTS_DIR / 'ranker_metrics.json'

NEG_PER_USER = 50 # negatives kept per training user (all positives are kept)
VAL_FRAC = 0.15 # share of train_rank users held out for early stopping, never sampled
TEST_CHUNK_USERS = 5_000 # test users scored at a time, 400 rows each
SEED = 0

PARAMS = dict(
    objective='lambdarank',
    metric='map',
    eval_at=[12],
    learning_rate=0.05,
    num_leaves=63,
    min_data_in_leaf=100,
    feature_fraction=0.8,
    bagging_fraction=0.8,
    bagging_freq=1,
    lambdarank_truncation_level=20,
    seed=SEED,
    verbose=-1,
)
NUM_BOOST_ROUND = 2000
EARLY_STOPPING = 100


def groups(df):
    '''rows per user, in the order the users appear (df is sorted by user_id)'''
    return df.groupby('user_id', sort=False).size().to_numpy()


def top12(df, pred_col):
    '''{user_id: [12 item ids]} ordered by pred_col descending (ties: better fused rank first)'''
    df = df.sort_values(['user_id', pred_col, 'cand_rank'], ascending=[True, False, True])
    top = df.groupby('user_id', sort=False).head(12)
    return top.groupby('user_id', sort=False)['item_id'].agg(list).to_dict()


def build_train_val():
    '''train_rank rows: training users negative sampled, validation users keep all 400 candidates'''
    cands = Candidates('train_rank').flat()

    # users with at least one purchase among their candidates, split by user
    pos_users = cands.loc[cands['label'] == 1, 'user_id'].unique()
    rng = np.random.default_rng(SEED)
    val_users = rng.choice(pos_users, size=int(len(pos_users) * VAL_FRAC), replace=False)
    is_val = cands['user_id'].isin(val_users)

    train_c = sample_negatives(cands[~is_val], NEG_PER_USER, seed=SEED)
    val_c = cands[is_val].reset_index(drop=True)
    del cands

    fb = FeatureBuilder('train_rank', np.concatenate([train_c['user_id'].unique(), val_users]))
    train, val = fb.frame(train_c), fb.frame(val_c)
    fb.close()
    return train, val


def train():
    '''trains on train_rank, saves the weights + meta immediately, returns the val metrics'''
    MODEL_DIR.mkdir(exist_ok=True)
    RESULTS_DIR.mkdir(exist_ok=True)

    t = time.time()
    train_df, val = build_train_val()
    print(f'train rows {len(train_df):,} ({train_df.user_id.nunique():,} users, {100 * train_df.label.mean():.2f} pct positive) | '
          f'val rows {len(val):,} ({val.user_id.nunique():,} users) | built in {time.time() - t:.0f}s')

    train_set = lgb.Dataset(train_df[FEATURE_COLS], label=train_df['label'], group=groups(train_df),
                            categorical_feature=CAT_COLS)
    val_set = lgb.Dataset(val[FEATURE_COLS], label=val['label'], group=groups(val),
                          categorical_feature=CAT_COLS, reference=train_set)

    t = time.time()
    model = lgb.train(PARAMS, train_set, num_boost_round=NUM_BOOST_ROUND, valid_sets=[val_set], valid_names=['val'],
                      callbacks=[lgb.early_stopping(EARLY_STOPPING), lgb.log_evaluation(50)])
    print(f'trained in {time.time() - t:.0f}s, best iteration {model.best_iteration}')

    # save right away, before anything else can fail
    model.save_model(str(MODEL_PATH), num_iteration=model.best_iteration)
    META_PATH.write_text(json.dumps({
        'feature_cols': FEATURE_COLS, 'cat_cols': CAT_COLS, 'params': PARAMS, 'best_iteration': model.best_iteration,
        'neg_per_user': NEG_PER_USER, 'val_frac': VAL_FRAC, 'seed': SEED,
        'trained_on': 'data/candidates/train_rank.npz', 'two_tower': 'models/two_tower.pt',
    }, indent=2))
    pd.DataFrame({
        'feature': model.feature_name(),
        'gain': model.feature_importance('gain'),
        'split': model.feature_importance('split'),
    }).sort_values('gain', ascending=False).to_csv(RESULTS_DIR / 'ranker_importance.csv', index=False)
    print(f'saved {MODEL_PATH}, {META_PATH.name}, results/ranker_importance.csv')

    # val: our own MAP@12 over the held out users (all have a positive among their candidates)
    val['pred'] = model.predict(val[FEATURE_COLS], num_iteration=model.best_iteration)
    val['neg_cand_rank'] = -val['cand_rank']
    val_truth = {u: set(items) for u, items in val[val.label == 1].groupby('user_id')['item_id'].agg(list).items()}
    metrics = {'val': {'ranker': evaluate(top12(val, 'pred'), val_truth, ks=(12,)),
                       'fused': evaluate(top12(val, 'neg_cand_rank'), val_truth, ks=(12,))}}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def score_test():
    '''ranks every test user's 400 candidates with the saved model, in chunks; adds test metrics to the metrics file'''
    model = lgb.Booster(model_file=str(MODEL_PATH))
    feature_cols = json.loads(META_PATH.read_text())['feature_cols']

    cands = Candidates('test')
    fb = FeatureBuilder('test')
    n = len(cands.user_ids)
    ranker_preds, fused_preds = {}, {}
    t = time.time()
    for lo in range(0, n, TEST_CHUNK_USERS):
        chunk = fb.frame(cands.flat(lo, lo + TEST_CHUNK_USERS))
        chunk['pred'] = model.predict(chunk[feature_cols])
        chunk['neg_cand_rank'] = -chunk['cand_rank'] # fused order = lowest cand_rank first
        ranker_preds |= top12(chunk, 'pred')
        fused_preds |= top12(chunk, 'neg_cand_rank')
        del chunk
        print(f'  test users {min(lo + TEST_CHUNK_USERS, n):,}/{n:,} ({time.time() - t:.0f}s)')
    fb.close()

    # every buyer of the test week; users without candidates score 0
    truth = load_truth('test')
    metrics = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    metrics['test'] = {'ranker': evaluate(ranker_preds, truth, ks=(12,)), 'fused': evaluate(fused_preds, truth, ks=(12,))}
    METRICS_PATH.write_text(json.dumps(metrics, indent=2))
    return metrics


def print_metrics(metrics):
    print('\n                  map@12   recall@12')
    for split in ('val', 'test'):
        for name in ('fused', 'ranker'):
            if split in metrics:
                r = metrics[split][name]
                print(f'{split + " " + name:16} {r["map@12"]:.4f}   {r["recall@12"]:.4f}')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train / score the LightGBM ranker.')
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--train-only', action='store_true', help='train + save, no test scoring')
    group.add_argument('--score-only', action='store_true', help='score test with the saved models/ranker.txt')
    args = parser.parse_args()

    if args.train_only:
        train()
    elif args.score_only:
        print_metrics(score_test())
    else:
        # each stage in its own process, one after the other: python keeps freed memory, so a stage run inside a
        # process that already trained would start several GB short. this parent holds no data
        for stage in ('--train-only', '--score-only'):
            subprocess.run([sys.executable, '-m', 'hm_clothes_rec.ranker.train_ranker', stage], check=True)
