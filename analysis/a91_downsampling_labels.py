"""Effect of downsampling by 10 on the real anomaly labels of the 140 thesis entities
(120 injected-label entities, proxy_holdout_entities.json, plus the 67 real-label entities, real_label_protocol.json;
47 shared). For each entity the test labels are loaded twice with the thesis loader (shared.datasets.load.load_data):
raw (downsampling=None) and as in the experiments (downsampling=10, max over non-overlapping windows of ten, left padding).
Per entity: raw anomaly segments, segments shorter than 10 points (stretched to a full window), gaps between segments
shorter than 10 points (can merge), segments after downsampling, anomaly rate raw and downsampled.
Run from CMA-AD/experiments, pinned."""
import sys, json, os
sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
import yaml
from shared.datasets.load import load_data

A = '../analysis/'
DATA = os.path.join('..', yaml.safe_load(open('../shared/Configs/config.yml'))['dataset_path'])
inj = json.load(open('proxy_holdout_entities.json'))['entity_sets']
real = json.load(open('real_label_protocol.json'))['entities']
ents = {(ds, e) for ds, es in inj.items() for e in es}
for e in real:
    ds = 'WADI' if e.startswith('wadi-') else 'SWAT' if e.startswith('swat-') else 'TSB-AD-M'
    ents.add((ds, e))
print('entities', len(ents))


def segments(y):
    y = np.asarray(y).astype(int).ravel(); d = np.diff(np.r_[0, y, 0])
    return np.flatnonzero(d == 1), np.flatnonzero(d == -1)   # starts, ends (exclusive)


rows = []
for ds, e in sorted(ents):
    try:
        raw = load_data(dataset=ds, group='test', entities=e, downsampling=None, min_length=256, root_dir=DATA, normalize=True, verbose=False)
        dwn = load_data(dataset=ds, group='test', entities=e, downsampling=10, min_length=256, root_dir=DATA, normalize=True, verbose=False)
        yr = raw.entities[0].labels.ravel(); yd = dwn.entities[0].labels.ravel()
    except Exception as ex:
        print('  failed', ds, e, repr(ex)[:120]); continue
    s, t = segments(yr); sd, _ = segments(yd); L = t - s; gaps = s[1:] - t[:-1]
    rows.append(dict(ds=ds, entity=e, n_raw=len(yr), n_ds=len(yd), segs=len(s), short=int((L < 10).sum()), gaps_short=int((gaps < 10).sum()),
                     segs_ds=len(sd), rate_raw=yr.mean(), rate_ds=yd.mean(), median_len=float(np.median(L)) if len(L) else np.nan))
t = pd.DataFrame(rows); t.to_pickle(A + 'a91_downsampling_labels.pkl')
print('loaded', len(t), 'entities')
S = t.segs.sum()
print(f'\n== all entities: {S} raw anomaly segments ==')
print(f'  shorter than 10 points: {t.short.sum()} ({t.short.sum() / S:.1%})')
print(f'  gaps shorter than 10 points: {t.gaps_short.sum()}; segments after downsampling {t.segs_ds.sum()} (merged away: {S - t.segs_ds.sum()}, {(S - t.segs_ds.sum()) / S:.1%})')
print(f'  median segment length (median over entities): {t.median_len.median():.0f} points')
print(f'  anomaly rate raw {t.rate_raw.mean():.4f}, downsampled {t.rate_ds.mean():.4f} (mean over entities); ratio median {(t.rate_ds / t.rate_raw).median():.3f}')
print(f'  entities with any segment shorter than 10: {(t.short > 0).sum()} of {len(t)}; with any merge: {(t.segs_ds < t.segs).sum()}')
print('\n== by dataset ==')
g = t.groupby('ds').agg(n=('entity', 'size'), segs=('segs', 'sum'), short=('short', 'sum'), segs_ds=('segs_ds', 'sum'),
                        rate_raw=('rate_raw', 'mean'), rate_ds=('rate_ds', 'mean'), med_len=('median_len', 'median'))
g['short_%'] = (100 * g.short / g.segs).round(1); g['merged_%'] = (100 * (g.segs - g.segs_ds) / g.segs).round(1)
print(g.round(4).to_string())
