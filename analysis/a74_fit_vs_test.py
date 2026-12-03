"""Experiment 1: does a closer fit to the training labels go with a worse test result? For every CMA-ES run (linear, AP surrogate), the gain in
training PR-AUC over the zero-iteration weights (decoded start: uniform on the first five detectors) is compared with the change of test
VUS-PR over the zero-iteration baseline of the same entity, mode, and seed. Proxy-label study (injected labels, 120 entities, 6 modes, 5 seeds) and,
for contrast, the real-label study (67 entities, 5 seeds). Spearman correlations over all runs, within entities (mean over entities), and after
removing entity means. Run from CMA-AD/experiments, pinned."""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import boot_ci
A = '../analysis/'; M = 10
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']; w0 = np.array([.2] * 5 + [0] * 5)
def summarize(d, lab):
    print(f'\n== {lab}: {len(d)} runs, {d.e.nunique()} entities ==')
    r = stats.spearmanr(d.dfit, d.dvus); print(f'  all runs: Spearman(training-fit gain, test VUS change) = {r[0]:+.3f} (p={r[1]:.3g}); mean training-fit gain {d.dfit.mean():+.3f}, mean test VUS change {d.dvus.mean():+.3f}')
    dm = d.assign(a=d.dfit - d.groupby('e').dfit.transform('mean'), b=d.dvus - d.groupby('e').dvus.transform('mean')); r = stats.spearmanr(dm.a, dm.b); print(f'  after removing entity means: {r[0]:+.3f} (p={r[1]:.3g})')
    w = d.groupby('e').apply(lambda g: stats.spearmanr(g.dfit, g.dvus)[0] if g.dfit.nunique() > 2 and g.dvus.nunique() > 2 else np.nan).dropna(); ci = boot_ci(w.values)
    print(f'  within entities: mean {w.mean():+.3f} [{ci[0]:+.3f},{ci[1]:+.3f}] over {len(w)} entities, negative in {(w<0).mean()*100:.0f}%')
    em = d.groupby('e')[['dfit', 'dvus']].mean(); r = stats.spearmanr(em.dfit, em.dvus); print(f'  across entity means: {r[0]:+.3f} (p={r[1]:.3g})')
# proxy-label study
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); V = {}; J = []
for rid, r in zip(m, rows):
    res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}; key = (r['dataset'], r['inject_mode'], int(r['seed_base']))
    if r['mode'] == 'dataset' and r['config'] == 'linear' and not r['max_weight_share']: arm = 'cma'
    elif r['mode'] == 'naive_baseline' and r['baseline_type'] == 'zero_iter_linear': arm = 'zero'
    else: continue
    for pe in res.get('per_entity') or []: V[(arm,) + key + (pe['entity'],)] = (pe.get('vus') or {}).get('VUS_PR', np.nan)
    if arm == 'cma' and r['inject_mode'] != 'random': J.append((rid,) + key)
def one(rid, ds, mode, seed):
    out = []
    for f in sorted(glob.glob(f'runs/{rid}/telemetry/{ds}/*/linear_ap_seed{seed}.npz')):
        z = np.load(f); e = f.split('/')[-2]; Xt, yt = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int); w = z['best_w'].astype(float)
        if yt.sum() == 0: continue
        out.append(dict(e=e, mode=mode, seed=seed, ds=ds, dfit=AP(yt, Xt @ w) - AP(yt, Xt @ w0)))
    return out
D = pd.DataFrame([x for o in Parallel(n_jobs=40)(delayed(one)(*j) for j in J) for x in o])
D['vc'] = [V.get(('cma', r.ds, r.mode, r.seed, r.e), np.nan) for r in D.itertuples()]; D['vz'] = [V.get(('zero', r.ds, r.mode, r.seed, r.e), np.nan) for r in D.itertuples()]
D['dvus'] = D.vc - D.vz; D = D.dropna(subset=['dfit', 'dvus']); summarize(D, 'injected labels (proxy-label study)'); D.to_pickle(A + 'a74_proxy.pkl')
# real-label study
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; REF = pd.read_pickle(A + 'ref64.pkl'); cm = T[T.arm == 'cma_linear_ap']; zz = T[T.arm == 'zero_iter_linear'].groupby('entity').vus.mean(); R = []
for r in cm.itertuples():
    x = REF[r.entity]; Xt, yt = x['Xtr'], x['ytr'].astype(int); R.append(dict(e=r.entity, seed=r.seed, dfit=AP(yt, Xt @ np.asarray(r.w, float)) - AP(yt, Xt @ w0), dvus=r.vus - zz[r.entity]))
R = pd.DataFrame(R); summarize(R, 'real labels (real-label study, AP surrogate)'); R.to_pickle(A + 'a74_real.pkl')
