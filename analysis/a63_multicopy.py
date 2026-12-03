"""Multi-copy rerun in the current proxy-label configuration (pool from
experiments/build_multicopy_holdout_grid.py) against pool 20261010-075221.
Run from CMA-AD/experiments, pinned:
    taskset -c 0-3 env OMP_NUM_THREADS=1 ../.venv/bin/python ../analysis/a63_multicopy.py pools/<multicopy-pool> | tee ../analysis/a63.log"""
import sys, json, csv, glob, collections; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import paired, holm, boot_ci
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']; SH = ['LOF','KNN','CBLOF','IFOR','RM','RNN','AE','HBOS','LODA','MCD']
MODES = ['spike', 'scale', 'noise', 'cutoff', 'contextual', 'speedup']; G5 = ['scale', 'noise', 'cutoff', 'contextual', 'speedup']
def entity_rows(rid, arm, ds, mode, seed):
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}; out = []
    for pe in res.get('per_entity') or []:
        w = pe.get('weights'); w = np.array([w.get(d, 0) for d in DET]) if isinstance(w, dict) else None
        out.append(dict(rid=rid, arm=arm, ds=ds, mode=mode, seed=seed, entity=pe['entity'], vus=(pe.get('vus') or {}).get('VUS_PR', np.nan), ap=pe['test_pr_auc'], f1=pe.get('test_f1_transfer'), w=w, diag=pe.get('final_copy_diagnostics')))
    return out
R = []
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv')))
for rid, r in zip(m, rows):
    arm = {'dataset': f"cma_{r['config']}" + ('_cap' if r['max_weight_share'] else ''), 'ga_baseline': 'ga'}.get(r['mode'], r['baseline_type'])
    if arm in ('cma_linear', 'uniform', 'zero_iter_linear'): R += entity_rows(rid, arm, r['dataset'], r['inject_mode'], int(r['seed_base']))
pool = sys.argv[1].rstrip('/')
for rid in json.load(open(f'{pool}/manifest.json'))['runs']:
    s = json.load(open(f'runs/{rid}/spec.json')); R += entity_rows(rid, 'cma_multicopy', s['dataset'], 'multicopy', int(s['seed']))
t = pd.DataFrame(R)
# best single and greedy forward on the AP surrogate, the objective of CMA-ES in this study (a51, as in a54's thesis tables)
q = pd.read_pickle('../analysis/proxy_aligned.pkl')
t = pd.concat([t[~t.arm.isin(['best_single', 'greedy_forward'])], q[q.arm.isin(['best_single_ap', 'greedy_forward_ap'])][['arm', 'ds', 'mode', 'seed', 'entity', 'vus', 'ap', 'f1']]], ignore_index=True)
t['f1'] = t.f1.astype(float); mc = t[t.arm == 'cma_multicopy']
print('multi-copy entity-runs', len(mc), 'entities', mc.entity.nunique(), 'per family', mc.drop_duplicates('entity').groupby('ds').size().to_dict())
E = t.groupby(['arm', 'mode', 'entity'])[['vus', 'ap', 'f1']].mean()
M = E.xs(('cma_multicopy', 'multicopy')); P = E.drop(index=['random', 'multicopy'], level='mode', errors='ignore').groupby(['arm', 'entity']).mean()
P5 = E[E.index.get_level_values('mode').isin(G5)].groupby(['arm', 'entity']).mean(); Rn = E.xs('random', level='mode')
ds_of = t.drop_duplicates('entity').set_index('entity').ds

print('\n== means (VUS / PR-AUC / F1); single-mode arms pooled over six informative modes ==')
print(f"  {'multi-copy CMA-ES':<30} {M.vus.mean():.3f} / {M.ap.mean():.3f} / {M.f1.mean():.3f}")
for lab, S in [('CMA-ES single-mode (6 modes)', P.loc['cma_linear']), ('CMA-ES single-mode (5 copy modes)', P5.loc['cma_linear']), ('CMA-ES random control', Rn.loc['cma_linear']),
               ('uniform', P.loc['uniform']), ('zero-iteration', P.loc['zero_iter_linear']), ('best single, AP (6 modes)', P.loc['best_single_ap']), ('greedy forward, AP (6 modes)', P.loc['greedy_forward_ap'])]:
    print(f'  {lab:<30} {S.vus.mean():.3f} / {S.ap.mean():.3f} / {S.f1.mean():.3f}')

print('\n== multi-copy minus comparator, Holm over the six comparators ==')
C = [('uniform', P.loc['uniform']), ('zero-iteration', P.loc['zero_iter_linear']), ('CMA-ES single-mode (5 copy modes)', P5.loc['cma_linear']),
     ('CMA-ES random control', Rn.loc['cma_linear']), ('best single (AP)', P.loc['best_single_ap']), ('greedy forward (AP)', P.loc['greedy_forward_ap'])]
for metric in ['vus', 'ap', 'f1']:
    rr = [paired(M[metric], S[metric]) for _, S in C]; ph = holm([r['p'] for r in rr]); print(f'  [{metric}]')
    for (lab, _), r, p in zip(C, rr, ph): print(f"    - {lab:<34} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] W/L {r['W']}/{r['L']} p={r['p']:.4f} Holm {p:.3f}")
print('\n  multi-copy vs each single copy mode (VUS):')
for md in G5:
    r = paired(M.vus, E.loc[('cma_linear', md)].vus); print(f"    - {md:<11} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.4f}")

print('\n== per family (VUS), Holm over 4 families ==')
for lab, S in [('uniform', P.loc['uniform']), ('CMA-ES single-mode (5)', P5.loc['cma_linear'])]:
    rr = {d: paired(M.vus[ds_of[M.index] == d], S.vus) for d in sorted(ds_of[M.index].unique())}; ph = holm([r['p'] for r in rr.values()])
    for (d, r), p in zip(rr.items(), ph): print(f"  MC - {lab:<24} {d:<9} n={r['n']} {r['diff']:+.3f} W/L {r['W']}/{r['L']} Holm {p:.3f}")

print('\n== which copy sets the minimum (final candidate, per entity-run) ==')
dg = [min(d, key=lambda x: x[1])[0] for d in mc['diag'] if d]
print(f'  n={len(dg)}', {k: f'{100 * v / len(dg):.0f}%' for k, v in collections.Counter(dg).most_common()} if dg else 'no diagnostics found')

print('\n== weights: effective number of detectors, seed consistency of the top detector ==')
def weight_stats(df):
    df = df[df.w.notna()]; neff = df.w.apply(lambda w: 1 / np.sum((w / w.sum()) ** 2))
    top = df.assign(top=df.w.apply(np.argmax)).groupby('entity').top.agg(lambda s: s.value_counts().iloc[0] / len(s))
    return neff.groupby(df.entity).mean(), top
sm = t[(t.arm == 'cma_linear') & t['mode'].isin(G5)]
for lab, df in [('multi-copy', mc), ('single-mode (5 copy modes)', sm)]:
    if lab == 'multi-copy': ne, top = weight_stats(df)
    else:
        parts = [weight_stats(g) for _, g in df.groupby('mode')]; ne = pd.concat([p[0] for p in parts], axis=1).mean(1); top = pd.concat([p[1] for p in parts], axis=1).mean(1)
    print(f'  {lab:<28} n_eff {ne.mean():.2f} | share of seeds agreeing on top detector {top.mean():.2f} | entities with same top in all seeds {(top == 1).mean():.0%}')
for d in sorted(mc.ds.unique()):
    s = mc[(mc.ds == d) & mc.w.notna()]; top = s.w.apply(np.argmax).map(lambda j: SH[j]).value_counts(normalize=True).head(3).round(2).to_dict(); print(f'  {d:<9} multi-copy top detector share {top}')

print('\n== chain: weights vs real test quality (Spearman over ten detectors, mean per entity) ==')
def chain(r):
    f = glob.glob(f'runs/{r.rid}/telemetry/{r.ds}/{r.entity}/*seed{r.seed}.npz')
    if not f or r.w is None: return None
    z = np.load(f[0]); X, y = z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int)
    if y.sum() == 0: return None
    real = np.array([AP(y, X[:, j]) for j in range(10)]); w = r.w / r.w.sum()
    return dict(entity=r.entity, arm=r.arm, w_real=stats.spearmanr(w, real)[0], top3_real=w[np.argsort(-real)[:3]].sum(), worse_real=w[np.argsort(-real)[5:]].sum())
ch = pd.DataFrame([x for x in Parallel(n_jobs=4)(delayed(chain)(r) for r in pd.concat([mc, sm]).itertuples()) if x])
for arm, g in ch.groupby('arm'):
    e = g.groupby('entity').w_real.mean().dropna(); ci = boot_ci(e.values)
    print(f'  {arm:<14} w~real {e.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={len(e)} | weight on 3 best (real) {100 * g.groupby("entity").top3_real.mean().mean():.0f}% | on worse half {100 * g.groupby("entity").worse_real.mean().mean():.0f}% | chance 30%')

print('\n== gap closure rho (a64 detector quality; random detector = pool mean, oracle = best single detector on test) ==')
Qd = pd.read_pickle('../analysis/a64_detector_quality.pkl')['proxy']
for met, j in [('vus', 0), ('ap', 1)]:
    ent = sorted(M.index); orc = np.array([Qd[e][j].max() for e in ent]); rnd = np.array([Qd[e][j].mean() for e in ent])
    for lab, S in [('multi-copy CMA-ES', M), ('CMA-ES single-mode (6 modes)', P.loc['cma_linear'])]:
        a = S[met].reindex(ent).values; rng = np.random.default_rng(0); idx = rng.integers(0, len(ent), (10000, len(ent)))
        ci = np.percentile((a[idx].mean(1) - rnd[idx].mean(1)) / (orc[idx].mean(1) - rnd[idx].mean(1)), [2.5, 97.5])
        print(f'  [{met}] {lab:<30} rho {(a.mean() - rnd.mean()) / (orc.mean() - rnd.mean()):+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}]')
print('\n== per family: detector best on the real test anomalies (a64 VUS-PR per detector) vs the multi-copy main detector ==')
for d in sorted(mc.ds.unique()):
    ent = sorted(mc[mc.ds == d].entity.unique()); V = np.array([Qd[e][0] for e in ent]); rk = (-V).argsort(1).argsort(1) + 1
    best = pd.Series([SH[j] for j in V.argmax(1)]).value_counts().head(3).to_dict()
    s = mc[(mc.ds == d) & mc.w.notna()]; top = s.w.apply(np.argmax); jt = top.value_counts().index[0]
    print(f'  {d:<9} n={len(ent)} real best {best} | multi-copy main {SH[jt]} in {100 * (top == jt).mean():.0f}% of runs, its mean real rank {rk[:, jt].mean():.1f} of 10')
