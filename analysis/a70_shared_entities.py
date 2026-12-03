"""(1) The 47 TSB-AD-M entities that occur in both studies: CMA-ES with injected labels (proxy-label study, AP surrogate) against
CMA-ES with real labels (real-label study, AP surrogate and exact PR-AUC), each relative to the uniform average on the same
entity. (2) Each method at its own best objective on the real-label entities. (3) Weight of the autoencoder on wadi-02 over the
five seeds. Inputs: pool 20261010-075221 (a50 loader) and thesis_real.pkl. Run from CMA-AD/experiments, pinned."""
import sys, json, csv; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from common import paired, holm
A = '../analysis/'
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); R = []
for rid, r in zip(m, rows):
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
    arm = {'dataset': f"cma_{r['config']}" + ('_cap' if r['max_weight_share'] else ''), 'ga_baseline': 'ga'}.get(r['mode'], r['baseline_type'])
    for pe in res.get('per_entity') or []:
        R.append(dict(arm=arm, ds=r['dataset'], mode=r['inject_mode'], entity=pe['entity'], vus=(pe.get('vus') or {}).get('VUS_PR', np.nan)))
P = pd.DataFrame(R); P = P[P['mode'] != 'random'].groupby(['arm', 'entity']).vus.mean()
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; Re = T.groupby(['arm', 'entity']).vus.mean()
shared = sorted(set(P.loc['cma_linear'].index) & set(Re.loc['cma_linear_ap'].index)); print('shared entities', len(shared))
def show(lab, d): r = paired(d, pd.Series(0.0, index=d.index)); print(f'  {lab:<52} mean {d.mean():+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} wins/losses {(d>0).sum()}/{(d<0).sum()}')
gp = (P.loc['cma_linear'] - P.loc['uniform']).loc[shared]; ga = (Re.loc['cma_linear_ap'] - Re.loc['uniform']).loc[shared]; ge = (Re.loc['cma_linear_pr_auc'] - Re.loc['uniform']).loc[shared]
print('\n== (1) CMA-ES minus uniform on the shared entities (VUS-PR) ==')
show('injected labels, AP surrogate (proxy study)', gp); show('real labels, AP surrogate', ga); show('real labels, exact PR-AUC', ge)
print('  mean VUS-PR on shared entities: proxy CMA %.3f uniform %.3f | real(AP) CMA %.3f uniform %.3f' % (P.loc['cma_linear'].loc[shared].mean(), P.loc['uniform'].loc[shared].mean(), Re.loc['cma_linear_ap'].loc[shared].mean(), Re.loc['uniform'].loc[shared].mean()))
r = paired(ga, gp); print(f'  gain real(AP) minus gain proxy: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
for a in ['best_single', 'greedy_forward']:
    d1 = (P.loc['cma_linear'] - P.loc[a]).loc[shared]; d2 = (Re.loc['cma_linear_ap'] - Re.loc[a + '_ap']).loc[shared]; print(f'  CMA-ES minus {a}: proxy {d1.mean():+.3f} | real (AP) {d2.mean():+.3f}')
print('\n== (2) each method at its own best objective, 67 real-label entities (VUS-PR) ==')
for a, b in [('cma_linear_range_pr_auc', 'greedy_forward_ap'), ('cma_linear_range_pr_auc', 'best_single_ap'), ('cma_linear_ap', 'greedy_forward_ap')]:
    r = paired(Re.loc[a], Re.loc[b]); print(f'  {a} - {b}: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} (means {Re.loc[a].mean():.3f}, {Re.loc[b].mean():.3f})')
print('\n== (3) wadi-02: autoencoder weight over the five CMA-ES seeds (exact PR-AUC) ==')
w = np.array([x for x in T[(T.arm == 'cma_linear_pr_auc') & (T.entity == 'wadi-02')].sort_values('seed').w]); ae = w[:, 6]
print('  AE weights by seed', ae.round(3), '| median %.3f, lower quartile %.3f, upper quartile %.3f' % (np.median(ae), *np.percentile(ae, [25, 75])))
