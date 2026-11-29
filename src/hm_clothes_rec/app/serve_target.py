'''
The serving cutoff: recommendations are made "the day after the data ends", using all history through 2020-09-22.

The original models look a target week up in splits.SPLITS (e.g. PopularityModel.fit('test')). Rather than edit
splits.py, register_serve_target() adds a 'serve' entry to that dict at runtime, in this process only, so the
original PopularityModel / FeatureBuilder accept 'serve' unchanged. Nothing is written to disk.
'''

from datetime import date, timedelta

from hm_clothes_rec.retrieve_clean import splits

SERVE = 'serve'
SERVE_CUTOFF = splits.LAST_DAY + timedelta(days=1) # 2020-09-23: first day after the data, nothing on or after it exists


def register_serve_target():
    '''make 'serve' a valid target for the original models (first day = SERVE_CUTOFF). safe to call repeatedly'''
    splits.SPLITS.setdefault(SERVE, (SERVE_CUTOFF, SERVE_CUTOFF + timedelta(days=6)))
    return SERVE_CUTOFF


def epoch_day(d):
    '''date -> days since 1970-01-01, the day format the two tower uses'''
    return (d - date(1970, 1, 1)).days
