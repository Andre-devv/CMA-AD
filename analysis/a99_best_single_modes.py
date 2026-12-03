"""Best single per injection mode (Results 5.6, modes figure): (1) best single and CMA-ES minus the uniform average per mode, Holm over the six modes;
(2) from the HOLDMO linear-prauc telemetry: per mode, Spearman over the ten detectors between AP on injected training anomalies and AP on real test anomalies,
the detector best single would pick (argmax injected AP), its rank on the real test anomalies, and how often it is the test-best detector. Run from CMA-AD/experiments."""
import sys, json, glob; sys.path.insert(0, '../analysis')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from scipy import stats
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import paired, holm, boot_ci
A = '../analysis/'
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']
MODES = ['spike', 'scale', 'noise', 'cutoff', 'contextual', 'speedup']
t = pd.read_pickle(A + 'a81_mo.pkl'); E = t.groupby(['arm', 'mode', 'entity']).vus.mean()
print('== (1) minus uniform per mode (VUS-PR, 120 entities), Holm over six modes ==')
for arm in ['best_single_pr_auc', 'cma_linear_pr_auc']:
    R = [paired(E[(arm, m)], E[('uniform', m)]) for m in MODES]; ph = holm([r['p'] for r in R])
    for m, r, q in zip(MODES, R, ph):
        print(f'  {arm:20s} {m:11s} {E[(arm, m)].mean():.3f} minus uniform {r["diff"]:+.3f} [{r["ci"][0]:+.3f}, {r["ci"][1]:+.3f}] W/L {r["W"]}/{r["L"]} p={r["p"]:.2g} Holm={q:.2g}')
ENT = json.load(open('proxy_holdout_entities.json'))['entity_sets']
def one(rid, ds, mode, seed, entity):
    f = glob.glob(f'runs/{rid}/telemetry/{ds}/{entity}/*seed{seed}.npz')
    if not f: return None
    z = np.load(f[0]); Xt, yt, X, y = z['base_model_predictions_train'].astype(float), z['y_true_train'].astype(int), z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int)
    if yt.sum() == 0 or y.sum() == 0: return None
    inj = np.array([AP(yt, Xt[:, j]) for j in range(10)]); real = np.array([AP(y, X[:, j]) for j in range(10)]); pick = int(np.argmax(inj))
    rank = int((real > real[pick]).sum()) + 1
    return dict(entity=entity, mode=mode, seed=int(seed), rho=stats.spearmanr(inj, real)[0], pick=DET[pick].split('_')[0], rank=rank, top=rank == 1,
                top3=rank <= 3, pick_real=real[pick], median_real=np.median(real))
jobs = []
for rid in json.load(open('pools/20261031-holdout-multiobjective/manifest.json'))['runs']:
    if not rid.endswith('-linear-prauc'): continue
    body = rid[len('HOLDMO') + 1:]; ds = next(d for d in sorted(ENT, key=len, reverse=True) if body.startswith(d + '-')); rest = body[len(ds) + 1:].split('-')
    if rest[0] == 'random': continue
    for pe in (json.load(open(f'runs/{rid}/status.json')).get('results') or {}).get('per_entity') or []: jobs.append(delayed(one)(rid, ds, rest[0], rest[1][1:], pe['entity']))
d = pd.DataFrame([x for x in Parallel(n_jobs=6)(jobs) if x]); print('\nruns', len(d), 'entities', d.entity.nunique())
print('== (2) per mode: injected-vs-real detector agreement and the detector best single picks (entity means) ==')
for m in MODES:
    x = d[d['mode'] == m]; g = x.groupby('entity')[['rho', 'top', 'top3', 'pick_real', 'median_real']].mean(); ci = boot_ci(g.rho.dropna().values)
    picks = x.pick.value_counts(normalize=True).head(3).round(2).to_dict()
    print(f'  {m:11s} rho {g.rho.mean():+.2f} [{ci[0]:+.2f},{ci[1]:+.2f}] | pick is test-best {100*g.top.mean():.0f}% top-3 {100*g.top3.mean():.0f}% (chance 10%/30%) | '
          f'picked real AP {g.pick_real.mean():.3f} vs median detector {g.median_real.mean():.3f} | most picked {picks}')
