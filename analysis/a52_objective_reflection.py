"""Objective comparison on the real-label suite (pool 20261008-231242): every method x
objective, train/test PR-AUC gap, and fitness-landscape flatness from CMA-ES telemetry.
Inputs thesis_real.pkl (a48). Run from CMA-AD/experiments, pinned."""
import sys, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from common import paired, holm
A = '../analysis/'
d = pd.read_pickle(A + 'thesis_real.pkl'); t, ref = d['t'], d['ref']
E = t.groupby(['arm', 'entity'])[['vus', 'ap', 'f1']].mean()
F = [('range_pr_auc', 'Range-aware PR-AUC'), ('ap', 'AP surrogate'), ('pr_auc', 'Exact PR-AUC'), ('profiled_sigmoid_f1', 'Sigmoid-F1'), ('f1', 'Hard F1')]
print('== VUS-PR by method x objective ==')
for f, lab in F:
    row = {m: E.loc[f'{m}_{f}'].vus.mean() for m in ('cma_linear', 'greedy_forward', 'best_single') if f'{m}_{f}' in E.index.get_level_values(0)}
    print(f'  {lab:<20}', '  '.join(f'{k} {v:.3f}' for k, v in row.items()))
print('  point-adj F1 baselines: greedy %.3f best single %.3f' % (E.loc['greedy_forward'].vus.mean(), E.loc['best_single'].vus.mean()))
print('== spread across the five objectives (max - min VUS) ==')
for mth in ('cma_linear', 'greedy_forward', 'best_single'):
    v = [E.loc[f'{mth}_{f}'].vus.mean() for f, _ in F]; print(f'  {mth:<16} {max(v) - min(v):.3f}')
print('== ranking vs threshold objectives (CMA-ES): pairwise VUS, Holm over all 10 pairs ==')
pairs = [(a, b) for i, (a, _) in enumerate(F) for b, _ in F[i + 1:]]; rr = [paired(E.loc[f'cma_linear_{a}'].vus, E.loc[f'cma_linear_{b}'].vus) for a, b in pairs]; ph = holm([r['p'] for r in rr])
for (a, b), r, p in zip(pairs, rr, ph): print(f'  {a:<20} - {b:<20} {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] Holm {p:.3f}')
def tele(rid):
    z = np.load(glob.glob(f'runs/{rid}/telemetry/**/*.npz', recursive=True)[0]); return z
print('== landscape and generalization per objective (CMA-ES linear, all seeds) ==')
out = []
for f, lab in F:
    for r in t[t.arm == f'cma_linear_{f}'].itertuples():
        z = tele(r.rid); e = ref[r.entity]; w = r.w / r.w.sum()
        out.append(dict(obj=lab, entity=r.entity, tie=np.mean(z['top_tie_fraction']), uniq=np.mean(z['unique_fitness_ratio']), ngen=len(z['fit_best']),
                        tr=AP(e['ytr'], e['Xtr'] @ w), te=AP(e['y'], e['X'] @ w), size=(w > 0.01).sum()))
o = pd.DataFrame(out).groupby(['obj', 'entity']).mean().groupby('obj').mean(); o['gap'] = o.tr - o.te
print(o[['tie', 'uniq', 'ngen', 'size', 'tr', 'te', 'gap']].round(3).loc[[l for _, l in F]].to_string())
