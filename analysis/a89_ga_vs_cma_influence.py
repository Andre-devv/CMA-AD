"""Influence of the detectors in GA-Ens (random-forest feature importance) against CMA-ES weights, real-label study.
Arms: ga_rf_pr_auc and cma_linear_pr_auc (both exact PR-AUC fitness), the 48 entities on which GA-Ens could be fitted, 5 seeds each.
GA-Ens influence = impurity-based feature_importances_ of the stored final random forest (fitted_meta_model.joblib), 0 for detectors
outside the selected subset. The forest was trained on X[:, isin(algorithm_list, ensemble)], so its columns follow the POOL order,
not sorted(ensemble). Every forest is checked by reproducing its stored test predictions (y_scores_test).
Run from CMA-AD/experiments: ../.venv/bin/python ../../CMA-AD-analysis/audit/a89_ga_vs_cma_influence.py > a89.log"""
import sys, json, glob, warnings; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, joblib; warnings.filterwarnings('ignore')
from scipy import stats
from common import paired, holm, boot_ci
A = '../analysis/'
DET = ['LOF_1', 'KNN_1', 'CBLOF_1', 'IFOREST_1', 'RM_1', 'RNN_1', 'AUTOENCODER_1', 'HBOS_1', 'LODA_1', 'MCD_1']
d = pd.read_pickle(A + 'thesis_real.pkl'); t, te_ap = d['t'], d['te_ap']
GA, CM = 'ga_rf_pr_auc', 'cma_linear_pr_auc'
ga = t[t.arm == GA].copy(); cm = t[t.arm == CM].copy()
ENT = sorted(set(ga.entity)); print('GA-Ens entities', len(ENT), '| GA runs', len(ga), '| CMA runs on these entities', len(cm[cm.entity.isin(ENT)]))

# ---- GA-Ens influence from the stored forests, with a check against the stored test predictions
G = {}; maxdiff = 0.0; nchk = 0; worst = None
for r in ga.itertuples():
    s = json.load(open(f'runs/{r.rid}/status.json')); pe = s['results']['per_entity'][0]; ens = pe['ensemble']
    assert list(pe['weights'].keys()) == DET
    mask = np.array([x in ens for x in DET]); rf = joblib.load(f'runs/{r.rid}/fitted_meta_model.joblib')
    assert rf.n_features_in_ == mask.sum() == len(ens), (r.rid, rf.n_features_in_, ens)
    z = np.load(glob.glob(f'runs/{r.rid}/telemetry/**/*.npz', recursive=True)[0])
    X = np.nan_to_num(z['base_model_predictions_test'][:, mask].astype(np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    dif = float(np.abs(rf.predict_proba(X)[:, 1] - z['y_scores_test']).max()); maxdiff = max(maxdiff, dif); nchk += 1
    if worst is None or dif > worst[0]: worst = (dif, r.rid)
    g = np.zeros(10); g[mask] = rf.feature_importances_; assert abs(g.sum() - 1) < 1e-6
    G[r.rid] = g
print(f'check: forests reproduce their stored test predictions in {nchk} runs, max abs difference {maxdiff:.2e} (run {worst[1]})')
ga['g'] = ga.rid.map(G)
cm = cm[cm.entity.isin(ENT)].copy(); cm['c'] = cm.w.map(lambda w: w / w.sum())
gs = {e: np.stack(x.g.values) for e, x in ga.groupby('entity')}; cs = {e: np.stack(x.c.values) for e, x in cm.groupby('entity')}

def eff(p): return 1.0 / (p ** 2).sum()
def jac(a, b): return (a & b).sum() / (a | b).sum()
rows = []
for e in ENT:
    o = np.argsort(-te_ap[e]); g, c = gs[e], cs[e]
    sg = g > 0; sc = c > 0.01
    pairs = [(i, j) for i in range(len(g)) for j in range(len(c))]
    sp = lambda a, b: stats.spearmanr(a, b).correlation
    rows.append(dict(entity=e,
        ga_top3=g[:, o[:3]].sum(1).mean(), cm_top3=c[:, o[:3]].sum(1).mean(),
        ga_worse=g[:, o[5:]].sum(1).mean(), cm_worse=c[:, o[5:]].sum(1).mean(),
        ga_eff=np.mean([eff(x) for x in g]), cm_eff=np.mean([eff(x) for x in c]),
        ga_k=sg.sum(1).mean(), cm_k=sc.sum(1).mean(), ga_k1=(sg.sum(1) == 1).mean(),
        ga_main_top3=np.mean([o[:3].tolist().count(int(np.argmax(x))) for x in g]), cm_main_top3=np.mean([o[:3].tolist().count(int(np.argmax(x))) for x in c]),
        same_main=np.mean([np.argmax(g[i]) == np.argmax(c[j]) for i, j in pairs]),
        jaccard=np.mean([jac(sg[i], sc[j]) for i, j in pairs]),
        rho=np.nanmean([sp(g[i], c[j]) for i, j in pairs]),
        ga_seed_jac=np.mean([jac(sg[i], sg[j]) for i in range(len(g)) for j in range(i)]), cm_seed_jac=np.mean([jac(sc[i], sc[j]) for i in range(len(c)) for j in range(i)]),
        ga_seed_main=np.mean([np.argmax(g[i]) == np.argmax(g[j]) for i in range(len(g)) for j in range(i)]), cm_seed_main=np.mean([np.argmax(c[i]) == np.argmax(c[j]) for i in range(len(c)) for j in range(i)])))
R = pd.DataFrame(rows).set_index('entity'); pd.to_pickle(dict(R=R, ga=ga[['rid', 'entity', 'seed', 'g']], cm=cm[['rid', 'entity', 'seed', 'c']]), A + 'a89.pkl')
def mci(x): x = x.dropna(); return f'{x.mean():.3f} [{boot_ci(x.values)[0]:.3f}, {boot_ci(x.values)[1]:.3f}]'
print('\n=== influence on the detectors that are best on the test split (per entity, seeds averaged; mean [95% bootstrap CI over entities]) ===')
for nm, a, b in [('mass on test-best 3 detectors', 'ga_top3', 'cm_top3'), ('mass on the worse half of the pool', 'ga_worse', 'cm_worse'), ('effective number of detectors', 'ga_eff', 'cm_eff')]:
    print(f'  {nm:<38} GA-Ens {mci(R[a])}   CMA-ES {mci(R[b])}')
ps = [paired(R.ga_top3, R.cm_top3), paired(R.ga_worse, R.cm_worse), paired(R.ga_eff, R.cm_eff)]; ph = holm([p['p'] for p in ps])
for nm, p, h in zip(['top3 mass', 'worse-half mass', 'effective number'], ps, ph): print(f"  GA - CMA {nm:<17} {p['diff']:+.3f} [{p['ci'][0]:+.3f}, {p['ci'][1]:+.3f}] p={p['p']:.4f} Holm(3) {h:.4f} W/L {p['W']}/{p['L']} n={p['n']}")
print('\n=== agreement between the two methods (pairs of seeds averaged per entity) ===')
print(f"  same main detector (largest influence)       {mci(R.same_main)}")
print(f"  Jaccard, GA subset vs CMA detectors > 0.01   {mci(R.jaccard)}")
print(f"  Spearman over the 10 detectors               {mci(R.rho)}")
print(f"  main detector among test-best 3: GA-Ens {mci(R.ga_main_top3)}  CMA-ES {mci(R.cm_main_top3)}")
print('\n=== size and stability ===')
print(f"  detectors with influence: GA-Ens subset {mci(R.ga_k)}   CMA-ES (> 0.01) {mci(R.cm_k)}")
allk = np.concatenate([(x > 0).sum(1) for x in gs.values()]); print('  GA-Ens subset size over all runs:', dict(zip(*np.unique(allk, return_counts=True))), '| runs with a single detector (importance 1.0 by construction):', f'{(allk == 1).sum()} of {len(allk)}')
print(f"  across seeds, Jaccard of the detector sets: GA-Ens {mci(R.ga_seed_jac)}  CMA-ES {mci(R.cm_seed_jac)}")
print(f"  across seeds, same main detector:           GA-Ens {mci(R.ga_seed_main)}  CMA-ES {mci(R.cm_seed_main)}")
print('\n=== without GA-Ens runs of size 1 (entities with at least one run of size >= 2, size-1 runs dropped) ===')
rows2 = []
for e in ENT:
    g = gs[e]; keep = (g > 0).sum(1) >= 2
    if keep.sum() == 0: continue
    o = np.argsort(-te_ap[e]); rows2.append(dict(entity=e, ga_top3=g[keep][:, o[:3]].sum(1).mean(), cm_top3=cs[e][:, o[:3]].sum(1).mean(), ga_eff=np.mean([eff(x) for x in g[keep]])))
R2 = pd.DataFrame(rows2).set_index('entity'); print(f'  entities {len(R2)}; mass on test-best 3: GA-Ens {mci(R2.ga_top3)} CMA-ES {mci(R2.cm_top3)}; effective number GA-Ens {mci(R2.ga_eff)}')
print('\nNOTE: impurity importance is computed on the training fit, splits among correlated detectors and is not a weight in a sum; compare mass and ranks, not magnitudes.')
