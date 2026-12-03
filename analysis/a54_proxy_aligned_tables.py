"""Proxy-label tables (Tables tab:results-base, tab:results-modes, tab:results-proxy) with best single and
greedy forward on the AP surrogate, the objective of CMA-ES and GA-Ens in this study (a51, proxy_aligned.pkl).
Same statistics as a50. Run from CMA-AD/experiments, pinned."""
import sys, json, csv; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import paired, holm
A = '../analysis/'
MODES = ['spike', 'scale', 'noise', 'cutoff', 'contextual', 'speedup']
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); R = []
for rid, r in zip(m, rows):
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
    arm = {'dataset': f"cma_{r['config']}" + ('_cap' if r['max_weight_share'] else ''), 'ga_baseline': 'ga'}.get(r['mode'], r['baseline_type'])
    for pe in res.get('per_entity') or []:
        R.append(dict(arm=arm, ds=r['dataset'], mode=r['inject_mode'], seed=int(r['seed_base']), entity=pe['entity'],
                      vus=(pe.get('vus') or {}).get('VUS_PR', np.nan), ap=pe['test_pr_auc'], f1=pe.get('test_f1_transfer')))
t = pd.DataFrame(R)
q = pd.read_pickle(A + 'proxy_aligned.pkl')
# validation of the recomputed PR-AUC and F1 against the stored point-adjusted-F1 baselines
for bt in ('best_single', 'greedy_forward'):
    x = q[q.arm == f'{bt}_pa_f1'].merge(t[t.arm == bt], on=['ds', 'mode', 'seed', 'entity'], suffixes=('', '_s'))
    print(f'check {bt}: n {len(x)} | max |PR-AUC diff| {(x.ap - x.ap_s).abs().max():.2e} | max |F1 diff| {(x.f1 - x.f1_s.astype(float)).abs().max():.2e}')
t = pd.concat([t, q[q.arm.isin(['best_single_ap', 'greedy_forward_ap'])][['arm', 'ds', 'mode', 'seed', 'entity', 'vus', 'ap', 'f1']]], ignore_index=True)
t['f1'] = t.f1.astype(float)
ds_of = t.drop_duplicates('entity').set_index('entity').ds
E = t.groupby(['arm', 'mode', 'entity'])[['vus', 'ap', 'f1']].mean()
Pm = E.drop(index='random', level='mode').groupby(['arm', 'entity']).mean(); Rn = E.xs('random', level='mode')
order = ['cma_linear', 'zero_iter_linear', 'uniform', 'random_k_subset', 'greedy_forward_ap', 'best_single_ap', 'ga', 'greedy_forward', 'best_single']
print('\n== base table (six informative modes pooled; random control separately) ==')
for a in order:
    r = paired(Pm.loc['cma_linear'].vus, Pm.loc[a].vus) if a != 'cma_linear' else None
    print(f'  {a:<18} VUS {Pm.loc[a].vus.mean():.3f} PR {Pm.loc[a].ap.mean():.3f} F1 {Pm.loc[a].f1.mean():.3f} | random VUS {Rn.loc[a].vus.mean():.3f}'
          + (f" | CMA - it {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.4f}" if r else ''))
B = ['zero_iter_linear', 'uniform', 'random_k_subset', 'greedy_forward_ap', 'best_single_ap', 'ga']
rr = [paired(Pm.loc['cma_linear'].vus, Pm.loc[b].vus) for b in B]
for b, p in zip(B, holm([r['p'] for r in rr])): print(f'  Holm CMA - {b}: {p:.4f}')
for b in ['uniform', 'best_single_ap', 'greedy_forward_ap']:
    r = paired(Pm.loc['cma_linear'].ap, Pm.loc[b].ap); print(f'  PR-AUC CMA - {b}: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
for b in ['best_single_ap', 'greedy_forward_ap']:
    r = paired(Pm.loc[b].vus, Rn.loc[b].vus); r2 = paired(Pm.loc[b].ap, Rn.loc[b].ap)
    print(f'  {b} informative - random: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} | PR {r2["diff"]:+.3f} p={r2["p"]:.4f}')
for b in ['best_single_ap', 'greedy_forward_ap']:
    r = paired(Pm.loc[b].vus, Pm.loc['uniform'].vus); print(f'  {b} - uniform: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
for b in ['best_single', 'greedy_forward']:
    r = paired(Pm.loc[f'{b}_ap'].vus, Pm.loc[b].vus); print(f'  {b}: AP surrogate - point-adjusted F1: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
print('\n== by mode: CMA, best single (AP), greedy (AP) ==')
for md in ['random'] + MODES:
    print(f'  {md:<11} CMA {E.loc[("cma_linear", md)].vus.mean():.3f} best single {E.loc[("best_single_ap", md)].vus.mean():.3f} (PA-F1 {E.loc[("best_single", md)].vus.mean():.3f}) greedy {E.loc[("greedy_forward_ap", md)].vus.mean():.3f}')
print('\n== per family (pooled informative modes, VUS), Holm over 4 families ==')
for b in ['uniform', 'best_single_ap', 'greedy_forward_ap']:
    d = Pm.loc['cma_linear'].vus - Pm.loc[b].vus; ps, out = [], []
    for f in sorted(ds_of.unique()):
        x = d[ds_of[d.index] == f]; ps.append(stats.wilcoxon(x).pvalue); out.append((f, len(x), x.mean(), (x > 0).sum(), (x < 0).sum()))
    for (f, n, mn, w, l), p in zip(out, holm(ps)): print(f'  CMA - {b:<17} {f:<9} n={n} {mn:+.3f} W/L {w}/{l} Holm {p:.3f}')
