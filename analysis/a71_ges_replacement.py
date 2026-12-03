"""Greedy ensemble selection with replacement (Caruana et al., 2004) as an additional baseline on the 67 real-label entities, exact PR-AUC
as selection criterion: start from the best single detector, add 50 times (with replacement) the detector that most improves the training
score of the averaged ensemble, and keep the best prefix. Weights are the counts of the best prefix, normalized. Compared with CMA-ES and
with greedy forward (without replacement, the version used in the thesis). Inputs thesis_real.pkl, ref64.pkl. Run from CMA-AD/experiments."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax
from common import paired
A = '../analysis/'
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; ref = pd.read_pickle(A + 'ref64.pkl'); M = 10; N = 50
def ges(X, y):
    counts = np.zeros(M); first = np.argmax([AP(y, X[:, j]) for j in range(M)]); counts[first] = 1; best, bc = AP(y, X[:, first]), counts.copy()
    for _ in range(N - 1):
        sc = [AP(y, X @ (counts + np.eye(M)[j])) for j in range(M)]; j = int(np.argmax(sc)); counts[j] += 1
        if sc[j] > best: best, bc = sc[j], counts.copy()
    return bc / bc.sum()
rows = []
for e in sorted(ref):
    r = ref[e]; w = ges(r['Xtr'], r['ytr'].astype(int)); vw = int(T[T.entity == e].vw.iloc[0]); s = r['X'] @ w
    rows.append(dict(entity=e, ap=AP(r['y'], s), vus=get_range_vus_roc(_minmax(s), r['y'], vw)['VUS_PR'], size=(w > 0.01).sum(), eff=1 / (w ** 2).sum()))
G = pd.DataFrame(rows).set_index('entity'); G.to_pickle(A + 'a71_ges.pkl')
E_ = T.groupby(['arm', 'entity'])[['vus', 'ap']].mean()
print('GES with replacement (N=50): VUS %.3f PR-AUC %.3f | detectors above 0.01: %.1f, effective number %.1f' % (G.vus.mean(), G.ap.mean(), G['size'].mean(), G.eff.mean()))
for a in ['cma_linear_pr_auc', 'greedy_forward_pr_auc', 'best_single_pr_auc', 'uniform']:
    r = paired(E_.loc[a].vus, G.vus); r2 = paired(E_.loc[a].ap, G.ap)
    print(f'  {a:<22} VUS {E_.loc[a].vus.mean():.3f} minus GES-repl: {r["diff"]:+.3f} [{r["ci"][0]:+.3f},{r["ci"][1]:+.3f}] p={r["p"]:.4f} | PR-AUC {r2["diff"]:+.3f} [{r2["ci"][0]:+.3f},{r2["ci"][1]:+.3f}] p={r2["p"]:.4f}')
