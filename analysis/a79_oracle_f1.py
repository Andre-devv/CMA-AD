"""Oracle-threshold F1 for the real-label comparison (Table tab:results-main, F1 column; Setup, metrics).
Composite event F1 (event recall x point precision, as in RAMSeS) at the threshold that maximizes it on the test split, per run, then
seeds averaged per entity, then mean over entities. Replaces the frozen-threshold F1 (threshold chosen on the training split).
Weight-based arms: score = X @ w on the float64 test scores of ref64.pkl; GES with replacement is recomputed with the a71 procedure;
GA-Ens uses the stored final test scores (telemetry y_scores_test). The frozen F1 is recomputed on the same runs as a check against
the stored values (thesis_real.pkl, column f1). Inputs thesis_real.pkl, ref64.pkl. Run from CMA-AD/experiments."""
import sys, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from shared.metrics import composite_f1_best, composite_f1_at_threshold
A = '../analysis/'
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); M = 10; NIT = 50
ARMS = ['cma_linear_pr_auc', 'greedy_forward_pr_auc', 'zero_iter_linear', 'uniform', 'best_single_pr_auc', 'random_k_subset',
        'best_single', 'greedy_forward', 'best_single_ap', 'greedy_forward_ap', 'cma_linear_ap']   # best_single / greedy_forward: point-adjusted F1
GA_ARMS = ['ga_rf_pr_auc', 'ga_rf_ap', 'ga_lr_ap', 'ga_gbm_ap', 'ga_svm_ap']


def ges(X, y):
    counts = np.zeros(M); first = np.argmax([AP(y, X[:, j]) for j in range(M)]); counts[first] = 1; best, bc = AP(y, X[:, first]), counts.copy()
    for _ in range(NIT - 1):
        sc = [AP(y, X @ (counts + np.eye(M)[j])) for j in range(M)]; j = int(np.argmax(sc)); counts[j] += 1
        if sc[j] > best: best, bc = sc[j], counts.copy()
    return bc / bc.sum()


def one(arm, entity, seed, w, stored):
    z = ref[entity]; y = np.asarray(z['y']).astype(int); w = np.asarray(w, float)
    s = np.asarray(z['X'], float) @ w
    orc = composite_f1_best(y, s)[0]
    thr = composite_f1_best(np.asarray(z['ytr']).astype(int), np.asarray(z['Xtr'], float) @ w)[1]
    frz = composite_f1_at_threshold(y, s, thr)[0]
    return dict(arm=arm, entity=entity, seed=seed, oracle=orc, frozen=frz, stored=stored)


def ga(arm, rid, entity, seed, stored):
    f = glob.glob(f'runs/{rid}/telemetry/*/{entity}/ga_*seed*.npz')
    if not f: return None
    z = np.load(f[0]); y = z['y_true_test'].astype(int); s = z['y_scores_test'].astype(float)
    return dict(arm=arm, entity=entity, seed=seed, oracle=composite_f1_best(y, s)[0], frozen=np.nan, stored=stored)


if __name__ == '__main__':
    jobs = [delayed(one)(r.arm, r.entity, r.seed, r.w, r.f1) for r in T[T.arm.isin(ARMS)].itertuples()]
    jobs += [delayed(one)('ges_replacement', e, 0, ges(ref[e]['Xtr'], ref[e]['ytr'].astype(int)), np.nan) for e in sorted(ref)]
    jobs += [delayed(ga)(r.arm, r.rid, r.entity, r.seed, r.f1) for r in T[T.arm.isin(GA_ARMS)].itertuples()]
    D = pd.DataFrame([x for x in Parallel(n_jobs=int(sys.argv[1]) if len(sys.argv) > 1 else 4)(jobs) if x])
    D.to_pickle(A + 'a79_oracle_f1.pkl')
    E = D.groupby(['arm', 'entity'])[['oracle', 'frozen', 'stored']].mean()
    print('check: frozen recomputed vs stored, max |diff| per run', float((D.frozen - D.stored).abs().max()), '| mean |diff| per run', float((D.frozen - D.stored).abs().mean()))
    print(f'{"arm":<24} {"n_ent":>5} {"oracle F1":>10} {"frozen F1 (recomputed)":>24} {"frozen F1 (stored)":>20}')
    for a in ARMS + ['ges_replacement'] + GA_ARMS:
        e = E.loc[a]; print(f'{a:<24} {len(e):>5} {e.oracle.mean():>10.3f} {e.frozen.mean():>24.3f} {e.stored.mean():>20.3f}')
    print('done')
