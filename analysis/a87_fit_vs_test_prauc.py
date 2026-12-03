"""a87, copy of a74 for exact PR-AUC (HOLDMO linear-prauc runs; real-label arm cma_linear_pr_auc). Experiment 1: does a closer fit to the training labels go with a worse test result? For every CMA-ES run (linear, exact PR-AUC as fitness function), the gain in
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
# injected-label study, exact PR-AUC (a81_mo.pkl holds VUS-PR per arm)
P = pd.read_pickle(A + 'a81_mo.pkl'); P = P[P['mode'] != 'random']
V = {(r.arm, r.ds, r['mode'] if False else r.mode, int(r.seed), r.entity): r.vus for r in P[P.arm.isin(['cma_linear_pr_auc', 'zero_iter_linear'])].itertuples()}
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']; J = []
for rid in json.load(open('pools/20261031-holdout-multiobjective/manifest.json'))['runs']:
    if not rid.endswith('-linear-prauc'): continue
    body = rid[len('HOLDMO') + 1:]; ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
    if rest[0] != 'random': J.append((rid, ds, rest[0], rest[1][1:]))
def one(rid, ds, mode, seed):
    out = []
    for f in sorted(glob.glob(f'runs/{rid}/telemetry/{ds}/*/linear_pr_auc_seed{seed}.npz')):
        z = np.load(f); e = f.split('/')[-2]; Xt, yt = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int); w = z['best_w'].astype(float)
        if yt.sum() == 0: continue
        out.append(dict(e=e, mode=mode, seed=seed, ds=ds, dfit=AP(yt, Xt @ w) - AP(yt, Xt @ w0)))
    return out
D = pd.DataFrame([x for o in Parallel(n_jobs=20)(delayed(one)(*j) for j in J) for x in o])
D['vc'] = [V.get(('cma_linear_pr_auc', r.ds, r.mode, int(r.seed), r.e), np.nan) for r in D.itertuples()]; D['vz'] = [V.get(('zero_iter_linear', r.ds, r.mode, int(r.seed), r.e), np.nan) for r in D.itertuples()]
D['dvus'] = D.vc - D.vz; D = D.dropna(subset=['dfit', 'dvus']); summarize(D, 'injected labels, exact PR-AUC'); D.to_pickle(A + 'a87_injected.pkl')
# real-label study
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; REF = pd.read_pickle(A + 'ref64.pkl'); cm = T[T.arm == 'cma_linear_pr_auc']; zz = T[T.arm == 'zero_iter_linear'].groupby('entity').vus.mean(); R = []
for r in cm.itertuples():
    x = REF[r.entity]; Xt, yt = x['Xtr'], x['ytr'].astype(int); R.append(dict(e=r.entity, seed=r.seed, dfit=AP(yt, Xt @ np.asarray(r.w, float)) - AP(yt, Xt @ w0), dvus=r.vus - zz[r.entity]))
R = pd.DataFrame(R); summarize(R, 'real labels, exact PR-AUC'); R.to_pickle(A + 'a87_real.pkl')
