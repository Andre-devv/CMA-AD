"""Experiment 4: why does GA-Ens end below a random detector in the proxy-label study, and do ties in the random-forest scores play a role?
From the stored final test scores (telemetry y_scores_test) of every GA-Ens run (random forest, AP fitness): number of distinct score values,
share of points at the most frequent value, and the share of (anomalous, normal) pairs that the scores tie. PR-AUC and VUS-PR as stored, PR-AUC when ties are
broken in the worst and the best way, and the PR-AUC of the plain average of the detectors the GA selected, for comparison. Proxy-label study (injected labels)
and real-label study. Run from CMA-AD/experiments, pinned."""
import sys, json, csv, glob; sys.path.insert(0, '../analysis'); sys.path.insert(0, '..')
import numpy as np, pandas as pd, warnings; warnings.filterwarnings('ignore')
from sklearn.metrics import average_precision_score as AP
from joblib import Parallel, delayed
A = '../analysis/'
DET = ['LOF_1','KNN_1','CBLOF_1','IFOREST_1','RM_1','RNN_1','AUTOENCODER_1','HBOS_1','LODA_1','MCD_1']
def tie_ap(s, y, mode):   # PR-AUC with ties broken pessimistically (normal first) or optimistically (anomalous first)
    key = np.lexsort((y if mode == 'worst' else -y, -s)) if False else None
    o = np.lexsort((-y if mode == 'best' else y, -s)); yy = y[o]; tp = np.cumsum(yy); prec = tp / np.arange(1, len(y) + 1); return float((prec * yy).sum() / max(yy.sum(), 1))
def stats_of(s, y, det_ap=None):
    n = len(s); vals, cnt = np.unique(s, return_counts=True); pos, neg = s[y == 1], s[y == 0]
    sp, sn = np.sort(pos), np.sort(neg); ties = (np.searchsorted(sn, sp, 'right') - np.searchsorted(sn, sp, 'left')).sum() / max(len(pos) * len(neg), 1)
    return dict(n=n, distinct=len(vals), distinct_share=len(vals) / n, top_share=cnt.max() / n, pair_ties=float(ties), ap=AP(y, s), ap_worst=tie_ap(s, y, 'worst'), ap_best=tie_ap(s, y, 'best'))
def one(f, sel, sel_ap=True):
    z = np.load(f); y = z['y_true_test'].astype(int); s = z['y_scores_test'].astype(float)
    if y.sum() == 0 or y.sum() == len(y): return None
    o = stats_of(s, y); X = z['base_model_predictions_test'].astype(float)
    idx = [DET.index(d) for d in sel if d in DET] if sel else list(range(10)); o['ap_selavg'] = AP(y, X[:, idx].mean(1)) if idx else np.nan
    o['ap_dets_mean'] = float(np.mean([AP(y, X[:, j]) for j in range(10)])); o['k'] = len(idx); return o
def collect(rids, label):
    jobs = []
    for rid, extra in rids:
        res = json.load(open(f'runs/{rid}/status.json')).get('results') or {}
        for pe in res.get('per_entity') or []:
            ens = pe.get('ensemble') or []; f = glob.glob(f'runs/{rid}/telemetry/*/{pe["entity"]}/ga_rf_*seed*.npz')
            if f: jobs.append((f[0], list(ens), extra, pe['entity'], (pe.get('vus') or {}).get('VUS_PR', np.nan)))
    R = Parallel(n_jobs=60)(delayed(one)(f, sel) for f, sel, _, _, _ in jobs); rows = []
    for (f, sel, extra, e, v), o in zip(jobs, R):
        if o: o.update(entity=e, vus=v, **extra); rows.append(o)
    D = pd.DataFrame(rows); print(f'\n== {label}: {len(D)} GA-Ens runs, {D.entity.nunique()} entities ==')
    print('  distinct score values: median %d (%.1f%% of points) | share of points at the most frequent value: mean %.1f%%, median %.1f%%' % (D.distinct.median(), 100 * D.distinct_share.median(), 100 * D.top_share.mean(), 100 * D.top_share.median()))
    print('  share of (anomalous, normal) pairs tied: mean %.1f%%, median %.1f%% | runs with more than half of the pairs tied: %.0f%%' % (100 * D.pair_ties.mean(), 100 * D.pair_ties.median(), 100 * (D.pair_ties > .5).mean()))
    print('  test PR-AUC: as computed %.3f | ties broken worst %.3f | best %.3f | plain average of the selected detectors %.3f | mean over the ten detectors %.3f' % (D.ap.mean(), D.ap_worst.mean(), D.ap_best.mean(), D.ap_selavg.mean(), D.ap_dets_mean.mean()))
    print('  stored VUS-PR %.3f; mean ensemble size %.1f' % (D.vus.mean(), D.k.mean()))
    print('  correlation of tied-pair share with PR-AUC: Spearman %+.2f' % D[['pair_ties', 'ap']].corr('spearman').iloc[0, 1]); return D
m = json.load(open('pools/20261010-075221-pool/manifest.json'))['runs']; rows = list(csv.DictReader(open('run_configs/bias_study_holdout.csv')))
pr = [(rid, dict(mode=r['inject_mode'], seed=int(r['seed_base']))) for rid, r in zip(m, rows) if r['mode'] == 'ga_baseline' and r.get('meta_model_type', 'rf') in ('rf', '')]
print('proxy GA runs', len(pr)); D1 = collect(pr, 'injected labels (proxy-label study)'); D1.to_pickle(A + 'a78_proxy.pkl')
T = pd.read_pickle(A + 'thesis_real.pkl')['t']; rr = [(rid, dict(mode='real', seed=int(sd))) for rid, sd in T[T.arm == 'ga_rf_ap'][['rid', 'seed']].drop_duplicates().itertuples(index=False)]
D2 = collect(rr, 'real labels (real-label study)'); D2.to_pickle(A + 'a78_real.pkl')
