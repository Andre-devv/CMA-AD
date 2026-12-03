"""Thesis numbers for the held-out injection study (pool 20261010-075221). Run from CMA-AD/experiments, pinned."""
import sys, json, csv, glob, os; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import paired, holm, boot_ci, cluster
A = '../analysis/'
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']; SH = ['LOF','KNN','CBLOF','IFOR','RM','RNN','AE','HBOS','LODA','MCD']
MODES = ['spike', 'scale', 'noise', 'cutoff', 'contextual', 'speedup']
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); R = []
for rid, r in zip(m, rows):
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
    arm = {'dataset': f"cma_{r['config']}" + ('_cap' if r['max_weight_share'] else ''), 'ga_baseline': 'ga'}.get(r['mode'], r['baseline_type'])
    for pe in res.get('per_entity') or []:
        w = pe.get('weights'); w = np.array([w.get(d, 0) for d in DET]) if isinstance(w, dict) else None
        R.append(dict(rid=rid, arm=arm, ds=r['dataset'], mode=r['inject_mode'], seed=int(r['seed_base']), entity=pe['entity'], vus=(pe.get('vus') or {}).get('VUS_PR', np.nan), ap=pe['test_pr_auc'], f1=pe.get('test_f1_transfer'), w=w, ntr=pe.get('n_train'), nte=pe.get('n_test'), rate_te=pe.get('anomaly_rate_test')))
t = pd.DataFrame(R); print('entity-runs', len(t), 'entities', t.entity.nunique())
ds_of = t.drop_duplicates('entity').set_index('entity').ds
print('per family: entities, median train (held-out half) and test length, test anomaly rate:'); print(t.drop_duplicates('entity').groupby('ds').agg(n=('entity', 'size'), ntr=('ntr', 'median'), nte=('nte', 'median'), rate=('rate_te', 'median')).round(3).to_string())
E = t.groupby(['arm', 'mode', 'entity'])[['vus', 'ap', 'f1']].mean()
Pm = E.drop(index='random', level='mode').groupby(['arm', 'entity']).mean(); Rn = E.xs('random', level='mode')
order = ['cma_linear', 'cma_threshold', 'cma_linear_cap', 'zero_iter_linear', 'uniform', 'random_k_subset', 'greedy_forward', 'best_single', 'ga']
print('\n== main table (pooled over six real modes; random control separately) ==')
for a in order:
    r = paired(Pm.loc['cma_linear'].vus, Pm.loc[a].vus) if a != 'cma_linear' else None
    print(f'  {a:<18} VUS {Pm.loc[a].vus.mean():.3f} PR {Pm.loc[a].ap.mean():.3f} F1 {Pm.loc[a].f1.mean():.3f} | random-label VUS {Rn.loc[a].vus.mean():.3f}' + (f" | CMA - it {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] p={r['p']:.4f}" if r else ''))
B = ['zero_iter_linear', 'uniform', 'random_k_subset', 'greedy_forward', 'best_single', 'ga']; rr = [paired(Pm.loc['cma_linear'].vus, Pm.loc[b].vus) for b in B]; ph = holm([r['p'] for r in rr])
for b, r, p in zip(B, rr, ph): print(f'  Holm CMA - {b}: {p:.4f}')
for b in ['uniform', 'best_single']: r = paired(Pm.loc['cma_linear'].ap, Pm.loc[b].ap); print(f'  PR-AUC CMA - {b}: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
for b in ['uniform', 'best_single']: r = paired(Pm.loc['cma_linear'].f1, Pm.loc[b].f1); print(f'  F1 CMA - {b}: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
print('\n== knob 1 (pooled real modes, VUS) ==')
for a, b in [('cma_threshold', 'cma_linear'), ('cma_linear_cap', 'cma_linear'), ('zero_iter_linear', 'cma_linear')]:
    r = paired(Pm.loc[a].vus, Pm.loc[b].vus); print(f'  {a} - {b}: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f}')
for a in ['cma_linear', 'greedy_forward', 'best_single', 'ga']:
    r = paired(Pm.loc[a].vus, Rn.loc[a].vus); r2 = paired(Pm.loc[a].ap, Rn.loc[a].ap); print(f'  {a} real modes - random control: VUS {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} | PR {r2["diff"]:+.3f} p={r2["p"]:.4f}')
print('\n== by mode (VUS): CMA, best single, CMA - uniform, CMA - zero-iter, CMA - random control; Holm over modes ==')
rows_ = []
for md in ['random'] + MODES:
    c = E.loc[('cma_linear', md)].vus; rows_.append((md, c.mean(), E.loc[('best_single', md)].vus.mean(), paired(c, E.loc[('uniform', md)].vus), paired(c, E.loc[('zero_iter_linear', md)].vus), paired(c, Rn.loc['cma_linear'].vus) if md != 'random' else None))
pu = holm([x[3]['p'] for x in rows_[1:]]); pz = holm([x[4]['p'] for x in rows_[1:]]); pr = holm([x[5]['p'] for x in rows_[1:]])
for i, (md, c, b, u, z, rc) in enumerate(rows_):
    print(f'  {md:<11} CMA {c:.3f} best single {b:.3f} | -uniform {u["diff"]:+.3f}' + (f' (Holm {pu[i-1]:.3f})' if i else '') + f' | -zero-iter {z["diff"]:+.3f}' + (f' (Holm {pz[i-1]:.3f})' if i else '') + (f' | -random {rc["diff"]:+.3f} (Holm {pr[i-1]:.3f})' if rc else ''))
print('\n== chain: rank correlations over the ten detectors, per run, mean per entity ==')
def chain(r):
    f = glob.glob(f'runs/{r.rid}/telemetry/{r.ds}/{r.entity}/*seed{r.seed}.npz')
    if not f: return None
    z = np.load(f[0]); Xt, yt, X, y = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int), z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int)
    if yt.sum() == 0 or y.sum() == 0: return None
    inj = np.array([AP(yt, Xt[:, j]) for j in range(10)]); real = np.array([AP(y, X[:, j]) for j in range(10)]); w = r.w / r.w.sum()
    sp = lambda a, b: stats.spearmanr(a, b)[0]
    return dict(entity=r.entity, ds=r.ds, mode=r.mode, seed=r.seed, w_inj=sp(w, inj), inj_real=sp(inj, real), w_real=sp(w, real), top3_inj=w[np.argsort(-inj)[:3]].sum(), top3_real=w[np.argsort(-real)[:3]].sum(),
                worse_real=w[np.argsort(-real)[5:]].sum(), real=real, inj=inj, w=w, rate=y.mean())
c = t[t.arm == 'cma_linear']; ch = pd.DataFrame([x for x in Parallel(n_jobs=4)(delayed(chain)(r) for r in c.itertuples()) if x]); ch.to_pickle(A + 'thesis_injection_chain.pkl')
cr = ch[ch['mode'] != 'random']
for k, lab in [('w_inj', 'weights ~ injected quality'), ('inj_real', 'injected ~ real quality'), ('w_real', 'weights ~ real quality')]:
    e = cr.groupby('entity')[k].mean().dropna(); ci = boot_ci(e.values); print(f'  {lab:<28} {e.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] n={len(e)}')
print('  weight on 3 best on injected %.0f%% | on 3 best on real %.0f%% | on worse half (real) %.0f%% | chance 30%%' % (100 * cr.groupby('entity').top3_inj.mean().mean(), 100 * cr.groupby('entity').top3_real.mean().mean(), 100 * cr.groupby('entity').worse_real.mean().mean()))
print('  by mode w~inj:', ch.groupby('mode').w_inj.mean().round(2).to_dict()); print('  by mode inj~real:', ch.groupby('mode').inj_real.mean().round(2).to_dict())
print('\n== per family (pooled real modes, VUS), Holm over 4 families ==')
for b in ['uniform', 'best_single']:
    d = (Pm.loc['cma_linear'].vus - Pm.loc[b].vus); ps = []; out = []
    for f in sorted(ds_of.unique()):
        x = d[ds_of[d.index] == f]; ps.append(stats.wilcoxon(x).pvalue); out.append((f, len(x), x.mean(), (x > 0).sum(), (x < 0).sum()))
    for (f, n, mn, w, l), p in zip(out, holm(ps)): print(f'  CMA - {b:<12} {f:<9} n={n} {mn:+.3f} W/L {w}/{l} Holm {p:.3f}')
print('\n== SKAB: per-detector test quality (AP / anomaly rate) and CMA weight; injected quality ==')
sk = cr[cr.ds == 'SKAB']; lift = np.stack([r.real / r.rate for r in sk.itertuples()]); Wk = np.stack(sk.w.values); inj = np.stack(sk.inj.values)
print(pd.DataFrame({'real lift': lift.mean(0), 'below random share': (lift < 1).mean(0), 'CMA weight': Wk.mean(0), 'injected AP rank': stats.rankdata(-inj.mean(0))}, index=SH).round(2).to_string())
fam = pd.DataFrame({'d': Pm.loc['cma_linear'].vus - Pm.loc['uniform'].vus}); fam['ds'] = ds_of[fam.index]
for j, dn in enumerate(SH):
    wj = cr.groupby('entity').apply(lambda g: np.mean([w[j] for w in g.w])); lj = cr.groupby('entity').apply(lambda g: np.mean([r.real[j] / r.rate for r in g.itertuples()]))
    s = fam[fam.ds == 'SKAB'].index; rho = stats.spearmanr(wj[s], fam.d[s]); print(f'  SKAB rho(weight on {dn}, CMA - uniform) {rho[0]:+.2f} p={rho[1]:.3f}')
