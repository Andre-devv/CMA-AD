"""Float64 score matrices for the real-label entities, rebuilt from the on-disk score cache.
The telemetry .npz stores base_model_predictions_* as float32, which merges close standardized scores into ties.
Raw cached scores are matched to the telemetry by labels and length, then standardized as in run_experiment.py
(median/IQR on train, std fallback, then 1; arcsinh; no clipping). Writes ref64.pkl."""
import glob, os, pickle, numpy as np, pandas as pd
C = '../.score_cache/'; A = '../analysis/'
DET = ['LOF_1', 'KNN_1', 'CBLOF_1', 'IFOREST_1', 'RM_1', 'RNN_1', 'AUTOENCODER_1', 'HBOS_1', 'LODA_1', 'MCD_1']
D = pd.read_pickle(A + 'thesis_real.pkl'); ref, t = D['ref'], D['t']; ds = t.groupby('entity').ds.first()
PREFIX = {'TSB-AD-M': 'TSB-AD-M', 'SWAT': 'SWAT', 'WADI': 'WADI'}

from collections import defaultdict
IDX = defaultdict(list)   # (entity, detector) -> [(data_fp, filename)] for current ('nocap') scores
for f in os.listdir(C):
    if not f.endswith('__nocap.pkl'): continue
    parts = f[:-len('.pkl')].split('__')
    if len(parts) == 6: IDX[(parts[1], parts[2])].append((parts[3], f))

def load(f):
    z = pickle.load(open(C + f, 'rb')); return np.asarray(z['entity_scores'], np.float64).ravel(), np.asarray(z['anomaly_labels']).ravel()

def data_fp(e, y):
    """Data fingerprint of the cached split whose labels equal y (found via the LOF scores)."""
    for fp, f in IDX[(e, 'LOF_1')]:
        s, lab = load(f)
        if len(s) == len(y) and (lab == y).all(): return fp
    return None

def raw(e, d, fp):
    fs = [f for q, f in IDX[(e, d)] if q == fp]
    return load(fs[0])[0] if len(fs) == 1 else None

out, bad = {}, []
for e in sorted(ref):
    r = ref[e]; cols_tr, cols_te, ok = [], [], True
    ftr, fte = data_fp(e, r['ytr']), data_fp(e, r['y'])
    for j, d in enumerate(DET):
        a = raw(e, d, ftr) if ftr else None; b = raw(e, d, fte) if fte else None
        if a is None or b is None: ok = False; break
        cols_tr.append(a); cols_te.append(b)
    if not ok: bad.append(e); continue
    Rtr, Rte = np.column_stack(cols_tr), np.column_stack(cols_te)
    Rtr = np.nan_to_num(Rtr, nan=0.0, posinf=1.0, neginf=0.0); Rte = np.nan_to_num(Rte, nan=0.0, posinf=1.0, neginf=0.0)
    med = np.median(Rtr, 0); q1, q3 = np.percentile(Rtr, [25, 75], 0); sp = q3 - q1
    sp = np.where(sp > 0, sp, Rtr.std(0)); sp = np.where(sp > 0, sp, 1.0)
    Xtr, X = np.arcsinh((Rtr - med) / sp), np.arcsinh((Rte - med) / sp)
    err = max(np.abs(Xtr - r['Xtr']).max(), np.abs(X - r['X']).max())
    out[e] = dict(Xtr=Xtr, ytr=r['ytr'], X=X, y=r['y'], max_err_vs_float32=err)
print('rebuilt', len(out), 'of', len(ref), '| missing:', bad)
print('max |float64 - float32 telemetry| per entity: median %.2e, max %.2e' % (np.median([v['max_err_vs_float32'] for v in out.values()]), max(v['max_err_vs_float32'] for v in out.values())))
pd.to_pickle(out, A + 'ref64.pkl')
