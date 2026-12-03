"""Dataset table (Experimental Setup, tab:datasets): median train length, test length and test anomaly rate per
family, separately for the real-label entities (thesis_real.pkl, a48) and the proxy-label entities
(test side from the pool status files as in a50, full train length from proxy_train_lengths.pkl).
Run from CMA-AD/experiments."""
import json, csv, numpy as np, pandas as pd
A = '../analysis/'
d = pd.read_pickle(A + 'thesis_real.pkl'); t, ref = d['t'], d['ref']; ds = t.drop_duplicates('entity').set_index('entity').ds
fam = lambda x: 'TSB-AD-M' if x.startswith('TSB') else x
R = pd.DataFrame([dict(fam=fam(ds[e]), ntr=len(r['ytr']), nte=len(r['y']), rate=np.mean(r['y'])) for e, r in ref.items()])
print('== real-label entities =='); print(R.groupby('fam').agg(n=('ntr', 'size'), train=('ntr', 'median'), test=('nte', 'median'), rate=('rate', 'median')).round(3).to_string())
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); P = {}
for rid, r in zip(m, rows):
    if r['mode'] != 'dataset' or r['config'] != 'linear' or r['max_weight_share']: continue
    for pe in (json.load(open(f'runs/{rid}/status.json')).get('results') or {}).get('per_entity') or []:
        P[(r['dataset'], pe['entity'])] = dict(fam=r['dataset'], nte=pe.get('n_test'), rate=pe.get('anomaly_rate_test'), half=pe.get('n_train'))
P = pd.DataFrame(P.values(), index=pd.MultiIndex.from_tuples(P.keys()))
L = pd.read_pickle(A + 'proxy_train_lengths.pkl').set_index(['ds', 'e']).n; P['train'] = L.reindex(P.index).values
print('\n== proxy-label entities (train = full native training split, half = held-out half used for injection) ==')
print(P.groupby('fam').agg(n=('nte', 'size'), train=('train', 'median'), half=('half', 'median'), test=('nte', 'median'), rate=('rate', 'median')).round(3).to_string())
