"""Does the ExplicitGES decoding matter? Decoding ablation for the linear encoding with exact PR-AUC.
Arms (same pycma loop as cma_es.optimizer._run_cma: x0 = 0, sigma0 = 0.5, maxiter 200, seed, defaults,
result = decode(es.result.xbest)):
  A thesis : softmax -> keep top k = 5 -> renormalize (cma_es.encodings.explicit_ges_continuous)
  B dense  : softmax only (weights on the simplex, no trim)
  C raw    : w = x, unconstrained real weights (Purucker et al.'s unconstrained baseline)
Inputs: stored standardized score matrices of the thesis real-label pool 20261008-231242 (linear / pr_auc runs).
Arm A is checked against the stored best_w of the same run (reproduction).
Usage (from CMA-AD/experiments): a94_decoding_ablation.py OUT.pkl N_ENTITIES SEEDS(comma) [N_JOBS]
N_ENTITIES = 0 means all 67."""
import sys, json, glob
sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
from common import *
import warnings, cma; warnings.filterwarnings('ignore')
from joblib import Parallel, delayed
from sklearn.metrics import average_precision_score as AP
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax, make_fitness
from cma_es.encodings import explicit_ges_continuous, _softmax

OUT, NENT, SEEDS = sys.argv[1], int(sys.argv[2]), [int(s) for s in sys.argv[3].split(',')]
NJ = int(sys.argv[4]) if len(sys.argv) > 4 else 16
K = 5
RUNS = {}
for rid in json.load(open('pools/20261008-231242-pool/manifest.json'))['runs']:
    if '-linear-pr_auc' not in rid: continue
    sp = json.load(open(f'runs/{rid}/spec.json'))
    if sp.get('real_label_split'): RUNS[(sp['entity'], sp['seed'])] = rid
ents = sorted({e for e, _ in RUNS})
if NENT: ents = list(np.random.default_rng(0).choice(ents, NENT, replace=False))
DEC = {'A_thesis': lambda x: explicit_ges_continuous(x, K), 'B_dense': lambda x: _softmax(np.asarray(x, float)), 'C_raw': lambda x: np.asarray(x, float)}

def run(e, seed):
    rid = RUNS[(e, seed)]
    z = np.load(glob.glob(f"runs/{rid}/telemetry/**/*.npz", recursive=True)[0])
    Xtr, ytr = z['base_model_predictions_train'].astype(np.float64), z['y_true_train'].astype(int)
    Xte, yte = z['base_model_predictions_test'].astype(np.float64), z['y_true_test'].astype(int)
    res = json.load(open(f'runs/{rid}/status.json'))['results']; res = (res.get('per_entity') or [res])[0]
    vw = int(res['vus_window']); f = make_fitness('pr_auc'); out = []
    for arm, dec in DEC.items():
        es = cma.CMAEvolutionStrategy(np.zeros(10), 0.5, {'maxiter': 200, 'seed': seed, 'verbose': -9})
        while not es.stop():
            X = es.ask(); es.tell(X, [-float(f(Xtr @ dec(x), ytr)) for x in X])
        w = dec(np.asarray(es.result.xbest)); s = Xte @ w
        o = dict(entity=e, seed=seed, arm=arm, train_pr=AP(ytr, Xtr @ w), test_pr=AP(yte, s),
                 vus=get_range_vus_roc(_minmax(s), yte, vw)['VUS_PR'], n_used=int((np.abs(w) > 0.01).sum()),
                 n_neg=int((w < -0.01).sum()), gens=int(es.countiter), w=w)
        if arm == 'A_thesis':
            o['repro_w'] = float(np.abs(w - z['best_w'].astype(np.float64)).max()); o['pool_test_pr'] = res['test_pr_auc']; o['pool_vus'] = res['vus']['VUS_PR'] if isinstance(res['vus'], dict) else res['vus']
        out.append(o)
    return out

jobs = [(e, s) for e in ents for s in SEEDS if (e, s) in RUNS]
print(f'entities {len(ents)} | seeds {SEEDS} | runs per arm {len(jobs)}', flush=True)
r = pd.DataFrame([o for L in Parallel(n_jobs=NJ)(delayed(run)(*j) for j in jobs) for o in L]); r.to_pickle(OUT)

a = r[r.arm == 'A_thesis']
print('reproduction of arm A: max |w - stored best_w| %.2e | max |test PR-AUC - pool| %.2e | max |VUS-PR - pool| %.2e'
      % (a.repro_w.max(), (a.test_pr - a.pool_test_pr).abs().max(), (a.vus - a.pool_vus).abs().max()))
E = r.groupby(['entity', 'arm'])[['train_pr', 'test_pr', 'vus', 'n_used', 'n_neg', 'gens']].mean().reset_index()
E['gap'] = E.train_pr - E.test_pr
print('\n== means over entities (seeds averaged per entity) ==')
print(E.groupby('arm')[['train_pr', 'test_pr', 'gap', 'vus', 'n_used', 'n_neg', 'gens']].mean().round(3).to_string())
print('\n== paired, entity level (other arm minus thesis arm A) ==')
P = E.pivot(index='entity', columns='arm')
for arm in ['B_dense', 'C_raw']:
    for m in ['vus', 'test_pr', 'gap']:
        v = paired(P[m][arm], P[m]['A_thesis'])
        print(f"  {arm:<8} {m:<8} {v['diff']:+.4f} CI[{v['ci'][0]:+.4f},{v['ci'][1]:+.4f}] W/L {v['W']}/{v['L']} p={v['p']:.4f}")
