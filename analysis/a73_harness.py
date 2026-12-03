"""Offline harness for the follow-up experiments of 2026-10-29: runs the project's own CMA-ES optimizer (cma_es.optimizer) on the stored
float64 score matrices of the real-label study (ref64.pkl) and scores the result like the pipeline (point-wise PR-AUC and VUS-PR with the
stored buffer length). `python a73_harness.py` validates the harness against the stored runs. Run from CMA-AD/experiments, pinned."""
import sys; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from cma_es.optimizer import optimize_ensemble, optimize_ensemble_staged
from cma_es.fitness import _minmax
from shared.metrics import get_range_vus_roc
A = '../analysis/'
_T = pd.read_pickle(A + 'thesis_real.pkl')['t']; REF = pd.read_pickle(A + 'ref64.pkl'); ENTS = sorted(REF)
VW = {e: int(g.vw.iloc[0]) for e, g in _T.groupby('entity')}
def score(e, s): r = REF[e]; return dict(ap=AP(r['y'], s), vus=get_range_vus_roc(_minmax(s), r['y'].astype(int), VW[e])['VUS_PR'])
def run(e, seed, config='linear', fitness='ap', **kw):
    r = REF[e]; Xt, yt = r['Xtr'], r['ytr'].astype(int); M = Xt.shape[1]
    if config == 'poly':
        params, enc, comb, es, n = optimize_ensemble_staged(Xt, yt, M, fitness=fitness, seed=seed, **kw)
    else:
        kw.setdefault('continuous', True)   # as in the real-label grid (build_real_label_grid.py)
        params, enc, comb, es, n = optimize_ensemble(Xt, yt, M, config=config, fitness=fitness, seed=seed, **kw)
    s = comb.combine(r['X'], params); o = score(e, s); o.update(entity=e, seed=seed, n=n, gens=int(es.countiter), w=np.asarray(params['w']), params=params)
    o['train_ap'] = AP(yt, comb.combine(Xt, params)); return o, es
def run32(e):   # same run on the float32 matrices of thesis_real.pkl (what the pipeline saved)
    r = pd.read_pickle(A + 'thesis_real.pkl')['ref'][e]; Xt, yt = r['Xtr'].astype(np.float32).astype(float), r['ytr'].astype(int)
    params, enc, comb, es, n = optimize_ensemble(Xt, yt, 10, config='linear', fitness='ap', seed=1, maxiter=200, continuous=True)
    return score(e, comb.combine(REF[e]['X'], params)), es
if __name__ == '__main__':
    import time; rows = []
    for e in ENTS[:6]:
        t0 = time.time(); o, es = run(e, 1, 'linear', 'ap', maxiter=200); o32, _ = run32(e); st = _T[(_T.arm == 'cma_linear_ap') & (_T.entity == e) & (_T.seed == 1)].iloc[0]
        rows.append((e[:22], round(o['vus'], 4), round(o32['vus'], 4), round(float(st.vus), 4), round(float(np.abs(o['w'] - np.asarray(st.w)).max()), 4), round(time.time() - t0, 1)))
    print('entity, VUS float64 data, VUS float32 data, VUS stored, max |w diff| (float64), seconds'); [print(r) for r in rows]
