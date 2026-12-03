"""Injection-rate sweep, pilot (pool 20261120-inject-rate-sweep, builder experiments/build_inject_rate_sweep_grid.py).
Linear CMA-ES, exact PR-AUC, seed 42, 120 entities, seven injection modes. Injected share of training points:
1, 3, 5, 10, 20, 35 % (multipliers 0.1 ... 3.5 on the base rate 0.10) plus 'matched' = the dataset's median real
test anomaly rate (UCR-Ind 0.7 %, TSB-AD-M 3.5 %, SMD 4.0 %, SKAB 35.7 %; uses test-label statistics, reference only).
Six informative modes pooled per entity (random mode reported separately as control). Uniform average from a81_mo.pkl
(label-free, seed mean). Paired Wilcoxon, Holm over the comparisons with the 10 % arm, 95 % bootstrap intervals (common.paired).
Reproducibility: the 10 % arm is compared entity by entity with HOLDMO-*-s42-linear-prauc.
Run from CMA-AD/experiments, pinned."""
import sys, json; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from common import paired, holm
A = '../analysis/'
POOL = '20261120-inject-rate-sweep'
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
ORDER = ['x0.1', 'x0.3', 'x0.5', 'x1', 'x2', 'x3.5', 'matched']
LABEL = {'x0.1': '1 %', 'x0.3': '3 %', 'x0.5': '5 %', 'x1': '10 %', 'x2': '20 %', 'x3.5': '35 %', 'matched': 'matched'}


def load(prefix, runs):
    R = []
    for rid in runs:
        body = rid[len(prefix) + 1:]
        ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
        res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
        for pe in res.get('per_entity') or []:
            R.append(dict(arm=rest[-1] if prefix == 'RATESWEEP' else 'holdmo', ds=ds, mode=rest[0], entity=pe['entity'],
                          vus=(pe.get('vus') or {}).get('VUS_PR', np.nan), ap=pe['test_pr_auc'], rate=pe.get('anomaly_rate_train')))
    return R


runs = json.load(open(f'pools/{POOL}/manifest.json'))['runs']
t = pd.DataFrame(load('RATESWEEP', runs))
print('entity-runs', len(t), 'of', sum(len(ENT[json.load(open(f'runs/{r}/spec.json'))['dataset']]) for r in runs))
print('\n== realized injected share of training points (mean over entity-runs, informative modes) ==')
print(t[t['mode'] != 'random'].groupby('arm').rate.mean().reindex(ORDER).round(4).to_string())

# reproducibility of the 10 % arm against the main injected-label study
ho = pd.DataFrame(load('HOLDMO', [f"HOLDMO-{r[len('RATESWEEP-'):].replace('-x1', '')}" for r in runs if r.endswith('-x1')]))
m = t[t.arm == 'x1'].merge(ho, on=['ds', 'mode', 'entity'], suffixes=('', '_h'))
print(f'\n== reproducibility: 10 % arm vs HOLDMO seed 42: {len(m)} pairs, max |diff VUS-PR| {np.nanmax(np.abs(m.vus - m.vus_h)):.2e} ==')

u = pd.read_pickle(A + 'a81_mo.pkl'); u = u[(u.arm == 'uniform') & (u['mode'] != 'random')].groupby('entity').vus.mean()
P = t[t['mode'] != 'random'].groupby(['arm', 'entity']).vus.mean(); Rn = t[t['mode'] == 'random'].groupby(['arm', 'entity']).vus.mean()
ds_of = t.drop_duplicates('entity').set_index('entity').ds

print(f'\n== VUS-PR by injection rate, six modes pooled ({P.loc["x1"].size} entities); uniform {u.mean():.3f} ==')
cmp = [a for a in ORDER if a != 'x1']; pv = [paired(P.loc[a], P.loc['x1'])['p'] for a in cmp]; ph = dict(zip(cmp, holm(pv)))
for a in ORDER:
    ru = paired(P.loc[a], u)
    s = f'  {LABEL[a]:<8} VUS {P.loc[a].mean():.3f} | minus uniform {ru["diff"]:+.3f} [{ru["ci"][0]:+.3f},{ru["ci"][1]:+.3f}] p={ru["p"]:.4f}'
    if a != 'x1':
        r1 = paired(P.loc[a], P.loc['x1']); s += f' | minus 10 % {r1["diff"]:+.3f} [{r1["ci"][0]:+.3f},{r1["ci"][1]:+.3f}] pHolm={ph[a]:.3f}'
    s += f' | random-mode control {Rn.loc[a].mean():.3f}'
    print(s)

print('\n== by dataset: CMA-ES minus uniform per rate ==')
for ds in ENT:
    ents = ds_of[ds_of == ds].index
    print(f'  {ds:<9} (n={len(ents):>2}) ' + ' '.join(f'{LABEL[a]}: {(P.loc[a] - u).reindex(ents).mean():+.3f}' for a in ORDER))
t.to_pickle(A + 'a90_rate_sweep.pkl')

print('\n== realized injected share per mode (mean over entities) ==')
print(t.pivot_table(index='mode', columns='arm', values='rate', aggfunc='mean')[ORDER].round(3).to_string())
print('\n== realized share at target 1 %, by dataset and mode ==')
print(t[t.arm == 'x0.1'].pivot_table(index='ds', columns='mode', values='rate', aggfunc='mean').round(3).to_string())

print('\n== median real test anomaly rate per dataset (basis of the matched arm; from the 10 % arm, anomaly_rate_test) ==')
rt = []
for rid in runs:
    if not rid.endswith('-x1') or '-spike-' not in rid: continue
    sp = json.load(open(f'runs/{rid}/spec.json')); res = json.load(open(f'runs/{rid}/status.json'))['results']
    rt += [(sp['dataset'], pe['anomaly_rate_test']) for pe in res['per_entity']]
rt = pd.DataFrame(rt, columns=['ds', 'rate'])
print(rt.groupby('ds').rate.median().round(6).to_string()); print('all entities median %.4f mean %.4f' % (rt.rate.median(), rt.rate.mean()))
