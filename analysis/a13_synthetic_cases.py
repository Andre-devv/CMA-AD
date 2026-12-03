"""Does the pipeline's own CMA-ES actually FIND the solution when the structure
an encoding is built for is present? Two synthetic cases, 2 structured detectors
+ 8 weakly informative distractors (M=10 as in the thesis), separate train/test
draws, the pipeline's own encodings/optimiser, AP surrogate, 5 seeds."""
import sys, warnings; sys.path.insert(0, '..'); warnings.filterwarnings('ignore')
import numpy as np, pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score as AP
from cma_es.optimizer import optimize_ensemble, optimize_ensemble_staged
def distractors(y, rng): return np.clip(rng.normal(0.35, 0.12, (len(y), 8)) + 0.05 * y[:, None], 0, 1)
def case_T(rng, N=6000):
    y = np.zeros(N, int); idx = rng.choice(N, 180, replace=False); sp, lv = idx[:90], idx[90:]; y[idx] = 1
    A = rng.uniform(0, 0.6, N); A[sp] = rng.uniform(0.8, 1, 90)
    B = rng.normal(0.40, 0.05, N); B[lv] = rng.normal(0.60, 0.05, 90)
    return np.column_stack([A, np.clip(B, 0, 1), distractors(y, rng)]), y
def case_P(rng, N=6000):
    y = np.zeros(N, int); reg = rng.random(N) < 0.15
    A = rng.normal(0.2, 0.05, N); B = rng.normal(0.2, 0.05, N); A[reg] = rng.normal(0.8, 0.05, reg.sum()); B[reg] = rng.normal(0.8, 0.05, reg.sum())
    idx = rng.choice(np.where(~reg)[0], 180, replace=False); y[idx] = 1; A[idx[:90]] = rng.normal(0.8, 0.05, 90); B[idx[90:]] = rng.normal(0.8, 0.05, 90)
    return np.column_stack([np.clip(A, 0, 1), np.clip(B, 0, 1), distractors(y, rng)]), y
def run(case, cfg, seed):
    rng = np.random.default_rng(100 + seed); gen = case_T if case == 'T' else case_P
    Str, ytr = gen(rng); Ste, yte = gen(rng)
    if cfg == 'polynomial': params, enc, comb, es, n = optimize_ensemble_staged(Str, ytr, 10, fitness='ap', seed=seed, int_maxiter=800)  # 800 was the library default when a13 ran
    else: params, enc, comb, es, n = optimize_ensemble(Str, ytr, 10, config=cfg, fitness='ap', seed=seed, continuous=True)
    out = dict(case=case, config=cfg, seed=seed, train=AP(ytr, comb.combine(Str, params)), test=AP(yte, comb.combine(Ste, params)), n_evals=n, w=np.round(params['w'], 2))
    if 'tau' in params: out['tau_A'] = float(params['tau'][0])
    if params.get('W_int') is not None: out['wAB'] = float(params['W_int'][0])
    return out
r = pd.DataFrame(Parallel(n_jobs=6)(delayed(run)(c, f, s) for c in 'TP' for f in ['linear', 'threshold', 'polynomial'] for s in range(1, 6))); r.to_pickle('scratch/audit/synthetic_cases.pkl')
print(r.groupby(['case', 'config'])[['train', 'test', 'n_evals']].agg(['mean', 'min', 'max']).round(3).to_string())
print(r[['case', 'config', 'seed', 'test', 'tau_A', 'wAB', 'w']].to_string())
