"""Soundness audit of the real-label suite (pool 20261008-231242). Run from experiments/."""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']
m = json.load(open('pools/20261008-231242-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/real_label_suite.csv'))); R = []
for rid, r in zip(m, rows):
    try: s = json.load(open(f'runs/{rid}/status.json'))
    except Exception: continue
    if s['phase'] != 'done': continue
    pe = (s.get('results', {}).get('per_entity') or s['batch_progress']['per_entity'])
    if not pe: continue
    pe = pe[0]; g = r['run_id'].split('-')[0]
    if r['mode'] == 'ga_baseline': arm = 'GA ' + r['meta_model_type']
    elif r['mode'] == 'naive_baseline': arm = r['baseline_type'] + (':' + r['fitness'] if r['fitness'] else '')
    else: arm = f"cmaes {r['config']}:{r['fitness']}" + ('+cap' if r['max_weight_share'] else '') + (':10gen' if r['maxiter'] == '10' else '')
    w = pe.get('weights'); w = np.array([w.get(d, 0) for d in DET]) if isinstance(w, dict) else None
    R.append(dict(rid=rid, group=g, arm=arm, mode=r['mode'], entity=r['entity'], seed=int(r['seed_base']), w=w, vus=pe['vus']['VUS_PR'], ap=pe['test_pr_auc'], f1=pe['test_f1_transfer'], f1o=pe.get('test_f1_oracle'), vw=pe.get('vus_window'), thr=pe.get('train_threshold_composite') or pe.get('train_threshold'), fbest=pe.get('fbest'), nev=pe.get('n_evals'), ngen=pe.get('n_generations'), stop=str(pe.get('stop')), flat=pe.get('flat_generation_fraction'), keys=pe))
t = pd.DataFrame(R); print('done runs', len(t))
# reference score matrices per entity from the CMA-ES pr_auc seed-1 telemetry
ref = {}
for _, r in t[(t.arm == 'cmaes linear:pr_auc') & (t.seed == 1)].iterrows():
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0]); ref[r.entity] = {k: z[k].astype(float) for k in ['base_model_predictions_train', 'y_true_train', 'base_model_predictions_test', 'y_true_test', 'y_scores_test']}
print('\n[A] score matrices (67 series x 10 detectors)')
a = []
for e, z in ref.items():
    Xt, X = z['base_model_predictions_train'], z['base_model_predictions_test']
    a.append(dict(e=e, const_tr=int((Xt.std(0) < 1e-12).sum()), const_te=int((X.std(0) < 1e-12).sum()), nonfin=int(not (np.isfinite(X).all() and np.isfinite(Xt).all())), amax=max(np.abs(X).max(), np.abs(Xt).max()), ytr=z['y_true_train'].mean(), yte=z['y_true_test'].mean(), ntr=len(Xt), nte=len(X)))
a = pd.DataFrame(a); print('  constant train cols %d, constant test cols %d, non-finite series %d, largest |score| %.1f' % (a.const_tr.sum(), a.const_te.sum(), a.nonfin.sum(), a.amax.max()))
print('  anomaly rate train: min %.4f median %.3f max %.3f | test: min %.4f median %.3f max %.3f | series without test anomalies %d, without train anomalies %d' % (a.ytr.min(), a.ytr.median(), a.ytr.max(), a.yte.min(), a.yte.median(), a.yte.max(), (a.yte == 0).sum(), (a.ytr == 0).sum()))
print('\n[B] every stored PR-AUC recomputed from weights x the reference score matrix (all linear-weight runs)')
def chk(r):
    if r.w is None or r.entity not in ref or 'polynomial' in r.arm or 'threshold' in r.arm or r.w.sum() <= 0: return None
    z = ref[r.entity]; return abs(AP(z['y_true_test'].astype(int), z['base_model_predictions_test'] @ r.w) - r.ap)
t['dap'] = [chk(r) for r in t.itertuples()]
d = t.dropna(subset=['dap']); print('  runs checked %d | max abs diff %.2e | runs off by more than 0.001: %d' % (len(d), d.dap.max(), (d.dap > 1e-3).sum()))
print(d[d.dap > 1e-3].groupby('arm').agg(n=('dap', 'size'), mean_diff=('dap', 'mean'), max_diff=('dap', 'max')).round(4).to_string())
bad = d[(d.dap > 1e-3) & ~d.arm.str.startswith('GA')]; print('  non-GA mismatches by series:', bad.groupby('entity').agg(n=('dap','size'), arms=('arm', lambda x: sorted(set(x))[:4]), seeds=('seed', lambda x: sorted(set(x)))).to_dict('index'))
print('\n[C] stored VUS-PR recomputed with the repository function (CMA-ES pr_auc seed 1, 67 series)')
from shared.metrics import get_range_vus_roc
from cma_es.fitness import estimate_buffer_length
import inspect, cma_es.fitness as F
def vus(e):
    z = ref[e]; y = z['y_true_test'].astype(int); s = z['y_scores_test']; r = t[(t.arm == 'cmaes linear:pr_auc') & (t.seed == 1) & (t.entity == e)].iloc[0]
    try: v = get_range_vus_roc(F._minmax(s), y, int(r.vw))['VUS_PR']
    except Exception as ex: return dict(e=e, err=repr(ex)[:120])
    return dict(e=e, re=float(v), st=r.vus, vw=r.vw, n=len(y))
v = pd.DataFrame(Parallel(n_jobs=4)(delayed(vus)(e) for e in ref))
if 're' in v: print('  max abs diff %.2e | off by >0.001: %d' % ((v.re - v.st).abs().max(), ((v.re - v.st).abs() > 1e-3).sum()))
if 'err' in v: print('  errors:', v.err.dropna().unique()[:3])
vw = t.dropna(subset=['vw']).groupby('entity').vw.nunique(); print('  VUS window identical across all arms of a series: %d of %d series | window min %d median %d max %d | at cap len//20: %d' % ((vw == 1).sum(), len(vw), v.vw.min(), v.vw.median(), v.vw.max(), (v.vw >= v.n // 20).sum()))
print('\n[D] determinism and duplicates')
for arm in ['uniform', 'best_single', 'greedy_forward', 'zero_iter_linear', 'zero_iter_threshold', 'random_k_subset', 'cmaes linear:ap', 'cmaes linear:pr_auc', 'cmaes linear:ap:10gen', 'GA rf']:
    x = t[(t.group.isin(['RLABEL', 'PRAUC'])) & (t.arm == arm)]; sd = x.groupby('entity').ap.std(); print(f'  {arm:<24} seeds {x.seed.nunique():>2} | series with identical PR-AUC across seeds: {(sd < 1e-12).sum()}/{len(sd)} | mean seed sd {sd.mean():.4f}')
zi = t[t.arm == 'zero_iter_linear']; print('  zero-iteration distinct weight vectors overall:', len({tuple(np.round(w, 4)) for w in zi.w}), '| picks', dict(zip(DET, np.mean([w > 0 for w in zi.w], 0).round(2))))
rk = t[t.arm == 'random_k_subset']; print('  random-k pick rate per detector:', dict(zip(DET, np.mean([w > 0 for w in rk.w], 0).round(2))))
g1 = t[(t.group == 'GAFIT')].set_index(['entity', 'seed']).ap; g2 = t[(t.group == 'RLABEL') & (t.arm == 'GA rf')].set_index(['entity', 'seed']).ap; c = g1.index.intersection(g2.index); print('  GA-Ens rf, the two groups, same series and seed: n=%d identical %d | mean abs diff %.4f' % (len(c), ((g1[c] - g2[c]).abs() < 1e-9).sum(), (g1[c] - g2[c]).abs().mean()))
print('\n[E] does the optimiser do its job on train? exact train PR-AUC of the chosen weights')
def trap(e, w): z = ref[e]; return AP(z['y_true_train'].astype(int), z['base_model_predictions_train'] @ w)
piv = {}
for arm, grp in [('cmaes linear:pr_auc', 'PRAUC'), ('greedy_forward:pr_auc', 'PRAUC'), ('best_single:pr_auc', 'PRAUC'), ('uniform', 'RLABEL'), ('cmaes linear:ap', 'RLABEL'), ('greedy_forward:ap', 'NAIVEFIT')]:
    x = t[(t.group == grp) & (t.arm == arm)]; piv[arm] = pd.Series([trap(r.entity, r.w) for r in x.itertuples()], index=x.entity).groupby(level=0).mean()
P = pd.DataFrame(piv); print('  mean train PR-AUC:', P.mean().round(3).to_dict())
print('  CMA-ES(pr_auc) train >= greedy(pr_auc) train on %d/%d series, >= best single on %d/%d ; mean gap vs greedy %+.4f' % ((P.iloc[:, 0] >= P.iloc[:, 1] - 1e-9).sum(), len(P), (P.iloc[:, 0] >= P.iloc[:, 2] - 1e-9).sum(), len(P), (P.iloc[:, 0] - P.iloc[:, 1]).mean()))
c1 = t[(t.arm == 'cmaes linear:pr_auc')]; tr = np.array([trap(r.entity, r.w) for r in c1.itertuples()]); dd = pd.DataFrame({'e': c1.entity.values, 'seed': c1.seed.values, 'fb': c1.fbest.values, 'tr': 0})
print('  stored fbest equals recomputed train PR-AUC: max abs diff %.2e (n=%d)' % (np.abs(tr - c1.fbest.abs().values).max(), len(c1))); dd['tr'] = tr; dd['d'] = dd.tr - dd.fb.abs(); print('  fbest sign', np.sign(dd.fb).value_counts().to_dict(), '| share within 1e-6: %.2f | diff quantiles' % (dd.d.abs() < 1e-6).mean(), dd.d.quantile([0, .1, .5, .9, 1]).round(4).tolist()); print(dd.reindex(dd.d.abs().sort_values().index[-6:]).round(4).to_string())
cm = t[t['mode'] == 'dataset']; print('  generations: median %d, hit maxiter %.0f%% | stop reasons:' % (cm.ngen.median(), 100 * cm.stop.str.contains('maxiter').mean()), cm.stop.str.extract(r"'(\w+)'")[0].value_counts().to_dict(), '| flat-generation share mean %.2f' % cm.flat.mean())
print('\n[F] train vs test (the generalisation gap), CMA-ES pr_auc: train PR-AUC %.3f, test %.3f | rank corr train-test over series %.2f' % (P.iloc[:, 0].mean(), t[t.arm == 'cmaes linear:pr_auc'].groupby('entity').ap.mean().mean(), P.iloc[:, 0].corr(t[t.arm == 'cmaes linear:pr_auc'].groupby('entity').ap.mean(), method='spearman')))
print('\n[G] frozen F1 and thresholds')
for arm, grp in [('cmaes linear:pr_auc', 'PRAUC'), ('cmaes linear:ap', 'RLABEL'), ('greedy_forward:ap', 'NAIVEFIT'), ('uniform', 'RLABEL'), ('best_single:ap', 'NAIVEFIT')]:
    x = t[(t.group == grp) & (t.arm == arm)]; out = []
    for r in x.itertuples():
        s = ref[r.entity]['base_model_predictions_test'] @ r.w; out.append((r.thr > s.max(), r.thr < s.min(), np.mean(s >= r.thr)))
    o = np.array(out, float); print(f'  {arm:<22} F1 = 0 in {100 * (x.f1 == 0).mean():.0f}% of runs | threshold above every test score {100 * o[:, 0].mean():.0f}% | below every test score {100 * o[:, 1].mean():.0f}% | median share flagged {100 * np.median(o[:, 2]):.1f}% | oracle F1 {x.f1o.mean():.3f}')
print('\n[H] weights')
for arm in ['cmaes linear:pr_auc', 'cmaes linear:ap', 'cmaes linear:ap+cap', 'cmaes linear:ap:10gen', 'greedy_forward:ap', 'greedy_forward:pr_auc']:
    x = t[t.arm == arm]; W = np.vstack(x.w.values); print(f'  {arm:<22} sum to 1: {np.allclose(W.sum(1), 1, atol=1e-6)} | negative: {(W < 0).sum()} | selected mean {np.mean((W > 1e-9).sum(1)):.1f} | max weight mean {W.max(1).mean():.2f} | pick rate', dict(zip([d[:-2] for d in DET], (W > 1e-9).mean(0).round(2))))
x = t[t.arm == 'cmaes linear:pr_auc']; sd = x.groupby('entity').apply(lambda g: len({tuple(np.round(w, 3)) for w in g.w})); print('  CMA-ES pr_auc: series where all 5 seeds give the same weights: %d/%d' % ((sd == 1).sum(), len(sd)))
print('\n[I] where the CMA-ES gain over uniform comes from (VUS-PR, per series)')
E_ = t.groupby(['arm', 'entity']).vus.mean(); d = (E_['cmaes linear:pr_auc'] - E_['uniform']).sort_values(); print('  mean %+.3f median %+.3f | top-5 gains sum %.2f of total %.2f | without the 5 largest gains: mean %+.3f' % (d.mean(), d.median(), d.tail(5).sum(), d.sum(), d.iloc[:-5].mean()))
ds = t.drop_duplicates('entity').set_index('entity'); print('  by source:', pd.DataFrame({'gain': d, 'src': [e.split('_')[1] if e[0].isdigit() else e.split('-')[0] for e in d.index]}).groupby('src').gain.agg(['size', 'mean']).round(3).T.to_dict())
t.drop(columns=['keys']).to_pickle('../analysis/suite_audit.pkl')
