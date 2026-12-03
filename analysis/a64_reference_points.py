"""Standard reference points of the TSAD model-selection literature (TSB-AutoAD, OneShot) for both suites:
per-series oracle (best single detector on the test labels), random detector (pool mean, the expected value of a
random pick), Globally Best (detector with the best mean on all other entities, leave-one-entity-out) and the gap
closure rho = (A - A_random) / (A_oracle - A_random), computed on entity means with a bootstrap CI.
Single-detector VUS-PR uses the pipeline's own get_range_vus_roc on the min-max scaled standardized column with the
run's stored vus_window. Run from CMA-AD/experiments, pinned:
    taskset -c 0-3 env OMP_NUM_THREADS=1 ../.venv/bin/python ../analysis/a64_reference_points.py | tee ../analysis/a64.log"""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
from common import paired, holm
from shared.metrics import get_range_vus_roc
from cma_es.fitness import _minmax
A = '../analysis/'
SH = ['LOF', 'KNN', 'CBLOF', 'IFOR', 'RM', 'RNN', 'AE', 'HBOS', 'LODA', 'MCD']
def det_quality(X, y, win):
    return np.array([get_range_vus_roc(_minmax(X[:, j]), y, win)['VUS_PR'] for j in range(X.shape[1])]), np.array([AP(y, X[:, j]) for j in range(X.shape[1])])
def rho_ci(a, rnd, orc, B=10000, seed=0):
    rng = np.random.default_rng(seed); n = len(a); idx = rng.integers(0, n, (B, n))
    r = (a[idx].mean(1) - rnd[idx].mean(1)) / (orc[idx].mean(1) - rnd[idx].mean(1)); return np.percentile(r, [2.5, 97.5])
def report(title, E, Q, methods, base, gb_main):
    """E: (arm, entity) -> vus/ap means; Q: entity -> (vus per detector, ap per detector)."""
    ent = sorted(Q); V = np.array([Q[e][0] for e in ent]); P = np.array([Q[e][1] for e in ent])
    print(f'\n######## {title}: {len(ent)} entities ########')
    for met, M in [('vus', V), ('ap', P)]:
        orc, rnd = pd.Series(M.max(1), ent), pd.Series(M.mean(1), ent)
        gbj = np.array([np.argmax(np.delete(M, i, 0).mean(0)) for i in range(len(ent))]); gb = pd.Series(M[np.arange(len(ent)), gbj], ent)
        print(f'\n== {met.upper()} ==  oracle (best single on test) {orc.mean():.3f} | random detector {rnd.mean():.3f} | Globally Best (LOO) {gb.mean():.3f}'
              f' | GB picks {pd.Series([SH[j] for j in gbj]).value_counts().to_dict()}')
        print(f'  {"method":<24} {"mean":>6} {"rho":>6} {"rho 95% CI":>16} {">= oracle":>9} {"n":>4}')
        rows = [('oracle (single, test)', orc), ('Globally Best (LOO)', gb), ('random detector', rnd)] + [(m, E.loc[m][met]) for m in methods]
        for lab, s in rows:
            s = s.reindex(ent).dropna(); e = s.index; a = s.values; ci = rho_ci(a, rnd[e].values, orc[e].values)
            r = (a.mean() - rnd[e].mean()) / (orc[e].mean() - rnd[e].mean())
            print(f'  {lab:<24} {a.mean():6.3f} {r:6.2f}  [{ci[0]:+.2f},{ci[1]:+.2f}] {100 * np.mean(a >= orc[e].values - 1e-12):8.0f}% {len(e):4d}')
        rr = [paired(E.loc[base][met], s_) for s_ in [gb, orc]]
        print(f'  {base} - Globally Best: {rr[0]["diff"]:+.3f} [{rr[0]["ci"][0]:+.3f},{rr[0]["ci"][1]:+.3f}] W/L {rr[0]["W"]}/{rr[0]["L"]} p={rr[0]["p"]:.4f}')
        print(f'  {base} - oracle (single): {rr[1]["diff"]:+.3f} [{rr[1]["ci"][0]:+.3f},{rr[1]["ci"][1]:+.3f}] W/L {rr[1]["W"]}/{rr[1]["L"]} p={rr[1]["p"]:.4f}')
        if met == 'vus' and gb_main:
            B = gb_main; res = [paired(E.loc[base].vus, E.loc[b].vus) for b in B]
            print('  Holm over the five main-table comparisons (thesis tab:results-main): ' + ', '.join(f'{b} {p:.4f}' for b, p in zip(B, holm([r['p'] for r in res]))))
            ph = holm([r['p'] for r in res + [rr[0]]])
            print('  Holm over the same five plus Globally Best: ' + ', '.join(f'{b} {p:.4f}' for b, p in zip(B + ['globally_best'], ph)))

# ---------------- real-label suite (pool 20261008-231242) ----------------
D = pd.read_pickle(A + 'thesis_real.pkl'); t = D['t']; R64 = pd.read_pickle(A + 'ref64.pkl')
win = t.groupby('entity').vw.first().astype(int)
Qr = dict(zip(sorted(R64), Parallel(n_jobs=4)(delayed(det_quality)(R64[e]['X'], R64[e]['y'], win[e]) for e in sorted(R64))))
Er = t.groupby(['arm', 'entity'])[['vus', 'ap']].mean()
# check: one-hot best-single picks recomputed from ref64 reproduce the stored VUS-PR
bs = t[t.arm == 'best_single_pr_auc']; chk = np.array([Qr[r.entity][0][np.argmax(r.w)] - r.vus for r in bs.itertuples()])
print(f'check best_single_pr_auc: recomputed - stored VUS-PR max |diff| {np.abs(chk).max():.2e}, mean {chk.mean():+.2e} (n={len(chk)})')
MR = ['cma_linear_pr_auc', 'cma_linear_ap', 'greedy_forward_pr_auc', 'greedy_forward', 'best_single_pr_auc', 'best_single', 'uniform', 'zero_iter_linear', 'random_k_subset', 'ga_rf_pr_auc']
report('REAL LABELS', Er, Qr, MR, 'cma_linear_pr_auc', ['greedy_forward_pr_auc', 'zero_iter_linear', 'uniform', 'best_single_pr_auc', 'random_k_subset'])

# ---------------- proxy-label suite (pool 20261010-075221), informative modes pooled ----------------
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv'))); Rp = []; one = {}
for rid, r in zip(m, rows):
    arm = {'dataset': f"cma_{r['config']}" + ('_cap' if r['max_weight_share'] else ''), 'ga_baseline': 'ga'}.get(r['mode'], r['baseline_type'])
    for pe in (json.load(open(f'runs/{rid}/status.json')).get('results') or {}).get('per_entity') or []:
        Rp.append(dict(arm=arm, mode=r['inject_mode'], entity=pe['entity'], vus=(pe.get('vus') or {}).get('VUS_PR', np.nan), ap=pe['test_pr_auc']))
        if arm == 'cma_linear' and pe['entity'] not in one: one[pe['entity']] = (rid, r['dataset'], int(r['seed_base']), pe.get('vus_window'))
tp = pd.DataFrame(Rp)
q = pd.read_pickle(A + 'proxy_aligned.pkl')   # best single and greedy forward on the AP surrogate (a51), as in the thesis tables
tp = pd.concat([tp, q[q.arm.isin(['best_single_ap', 'greedy_forward_ap'])][['arm', 'mode', 'entity', 'vus', 'ap']]], ignore_index=True); Ep = tp[tp['mode'] != 'random'].groupby(['arm', 'entity'])[['vus', 'ap']].mean()
def proxy_q(e, rid, ds, seed, w):
    z = np.load(glob.glob(f'runs/{rid}/telemetry/{ds}/{e}/*seed{seed}.npz')[0]); return det_quality(z['base_model_predictions_test'].astype(float), z['y_true_test'].astype(int), int(w))
Qp = dict(zip(sorted(one), Parallel(n_jobs=4)(delayed(proxy_q)(e, *one[e]) for e in sorted(one))))
# check: the test standardization depends on the run's (injected) train split; single-detector quality must not
e0 = sorted(one)[0]; alt = next(r for r, rw in zip(m, rows) if rw['config'] == 'linear' and not rw['max_weight_share'] and rw['dataset'] == one[e0][1] and rw['inject_mode'] == 'scale' and rw['seed_base'] == '46')
print(f'\ncheck proxy invariance on {e0}: max |VUS diff| between two runs {np.abs(proxy_q(e0, alt, one[e0][1], 46, one[e0][3])[0] - Qp[e0][0]).max():.2e}')
MP = ['cma_linear', 'greedy_forward_ap', 'best_single_ap', 'uniform', 'zero_iter_linear', 'random_k_subset', 'ga']
report('PROXY LABELS (six informative modes pooled)', Ep, Qp, MP, 'cma_linear', None)
pd.to_pickle(dict(real=Qr, proxy=Qp), A + 'a64_detector_quality.pkl')
