"""OneShot / k-Shot (Lee et al., arXiv 2610.16219, code github.com/seunghan96/one_shot, oneshot/core.py) on the
real-label suite, against CMA-ES with exact PR-AUC. Method: accuracy of every detector on the labeled part, softmax
with temperature tau, weighted sum of the standardized scores. Inputs are the same float64 standardized matrices
CMA-ES sees (ref64.pkl); the paper's own z-score over the full series would read test statistics.
Variants: accuracy = VUS-PR on the full labeled train split (k-Shot with every label, main) | PR-AUC on it |
the paper's observed part (train events plus as many random train points as normal, 8 draws) with VUS-PR, tau=0.02 only.
tau = 0.02 (the paper's value, nothing tuned here) and tau chosen leave-one-entity-out on the paper's grid.
Top-k averages by train VUS-PR as in the paper's baselines. Run from CMA-AD/experiments, pinned:
    taskset -c 0-3 env OMP_NUM_THREADS=1 ../.venv/bin/python ../analysis/a65_oneshot.py | tee ../analysis/a65.log"""
import sys, os; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import paired, holm, boot_ci
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax
A = '../analysis/'
TAUS = (0.01, 0.02, 0.035, 0.05, 0.075, 0.1, 0.15, 0.3); TAU0 = 0.02; TOPK = (2, 3, 5); DRAWS = 8
D = pd.read_pickle(A + 'thesis_real.pkl'); t = D['t']; R64 = pd.read_pickle(A + "ref64.pkl"); ENT = sorted(R64)[:int(os.environ.get("A65_N", 10**6))]
win = t.groupby('entity').vw.first().astype(int)
vus = lambda y, s, w: get_range_vus_roc(_minmax(s), y, w)['VUS_PR']
def events(y):
    d = np.diff(np.r_[0, y, 0]); return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1)))
def soft(acc, tau):
    acc = np.nan_to_num(acc, nan=np.nanmin(acc)); w = np.exp((acc - acc.max()) / tau); return w / w.sum()
def entity(e):
    r = R64[e]; Xtr, ytr, X, y, w = r['Xtr'], r['ytr'], r['X'], r['y'], win[e]; M = Xtr.shape[1]
    acc = {'vus_train': np.array([vus(ytr, Xtr[:, j], w) for j in range(M)]), 'ap_train': np.array([AP(ytr, Xtr[:, j]) for j in range(M)])}
    rng = np.random.default_rng(0); ev = events(ytr); draws = []
    for _ in range(DRAWS):   # paper protocol: every train event plus an equal number of uniformly drawn train points
        seen = np.zeros(len(ytr), bool)
        for s, f in ev: seen[s:f] = True
        seen[rng.choice(len(ytr), int(seen.sum()), replace=False)] = True
        draws.append(np.array([vus(ytr[seen], Xtr[seen, j], min(w, max(1, seen.sum() // 20))) for j in range(M)]))
    out = dict(entity=e, n_events=len(ev))
    for k, a in acc.items():
        for tau in TAUS:
            z = X @ soft(a, tau); out[f'{k}|{tau}'] = (vus(y, z, w), AP(y, z))
        out[f'w_{k}'] = soft(a, TAU0)
    res = [(vus(y, X @ soft(a, TAU0), w), AP(y, X @ soft(a, TAU0))) for a in draws]; out['paper_window'] = tuple(np.mean(res, 0))   # tau=0.02 only (cost)
    for k in TOPK:
        sel = np.argsort(-acc['vus_train'])[:k]; z = X[:, sel].mean(1); out[f'top{k}'] = (vus(y, z, w), AP(y, z))
    return out
O = pd.DataFrame(Parallel(n_jobs=4)(delayed(entity)(e) for e in ENT)).set_index('entity')
E = t.groupby(['arm', 'entity'])[['vus', 'ap']].mean(); C = 'cma_linear_pr_auc'
S = {}
S['OneShot paper_window tau=0.02'] = O['paper_window']
for k in ['vus_train', 'ap_train']:
    G = {tau: O[f'{k}|{tau}'] for tau in TAUS}
    S[f'OneShot {k} tau=0.02'] = G[TAU0]
    pick = {}; loo_v, loo_a = {}, {}
    for e in ENT:   # leave-one-entity-out tau: best mean test VUS-PR over the other entities
        tau = max(TAUS, key=lambda u: np.mean([G[u][x][0] for x in ENT if x != e])); pick[e] = tau; loo_v[e], loo_a[e] = G[tau][e]
    S[f'OneShot {k} tau=LOO'] = pd.Series({e: (loo_v[e], loo_a[e]) for e in ENT}); print(f'LOO tau picks ({k}):', pd.Series(pick).value_counts().to_dict())
for k in TOPK: S[f'top-{k} average (train VUS-PR)'] = O[f'top{k}']
S = {n: pd.DataFrame(s.tolist(), index=s.index, columns=['vus', 'ap']) for n, s in S.items()}
Q = pd.read_pickle(A + 'a64_detector_quality.pkl')['real'] if os.path.exists(A + 'a64_detector_quality.pkl') else None
def rho(s, met):
    if Q is None: return ''
    j = 0 if met == 'vus' else 1; orc = np.array([Q[e][j].max() for e in s.index]); rnd = np.array([Q[e][j].mean() for e in s.index])
    return f' rho {(s.mean() - rnd.mean()) / (orc.mean() - rnd.mean()):.2f}'
print(f'\n== means over {len(ENT)} entities (VUS-PR / PR-AUC) ==')
for lab, s in [('CMA-ES exact PR-AUC', E.loc[C]), ('CMA-ES AP surrogate', E.loc['cma_linear_ap']), ('greedy forward (PR-AUC)', E.loc['greedy_forward_pr_auc']),
               ('best single (PR-AUC)', E.loc['best_single_pr_auc']), ('uniform', E.loc['uniform'])] + list(S.items()):
    print(f'  {lab:<36} {s.vus.mean():.3f}{rho(s.vus, "vus")} / {s.ap.mean():.3f}{rho(s.ap, "ap")}')
print('\n== CMA-ES (exact PR-AUC) minus each OneShot variant / top-k; Holm over the rows of each metric ==')
for met in ['vus', 'ap']:
    rr = [paired(E.loc[C][met], s[met]) for s in S.values()]; ph = holm([r['p'] for r in rr]); print(f'  [{met}]')
    for n, r, p in zip(S, rr, ph): print(f"    - {n:<36} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] W/L {r['W']}/{r['L']} p={r['p']:.4f} Holm {p:.4f}")
main = S['OneShot vus_train tau=0.02']
print('\n== main variant against the other baselines (VUS-PR) ==')
for b in ['greedy_forward_pr_auc', 'best_single_pr_auc', 'uniform', 'zero_iter_linear']:
    r = paired(main.vus, E.loc[b].vus); print(f"  OneShot - {b:<22} {r['diff']:+.3f} [{r['ci'][0]:+.3f},{r['ci'][1]:+.3f}] W/L {r['W']}/{r['L']} p={r['p']:.4f}")
one = O.n_events == 1; d = (E.loc[C].vus - main.vus).reindex(ENT)
print(f'\n== by number of train events: CMA-ES - OneShot VUS-PR | single event n={one.sum()} {d[one].mean():+.3f} | several n={(~one).sum()} {d[~one].mean():+.3f}')
W = np.stack(O['w_vus_train'].values); print(f'OneShot weights (tau=0.02): effective number {np.mean(1 / (W ** 2).sum(1)):.2f}, max weight {W.max(1).mean():.2f}, '
      f'one-hot (max>0.99) {100 * np.mean(W.max(1) > 0.99):.0f}% of entities')
pd.to_pickle(dict(O=O, S=S), A + 'a65_oneshot.pkl')
