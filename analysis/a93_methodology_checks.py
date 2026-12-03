"""Evidence for three statements in the Methodology chapter (score standardization, ExplicitGES trim).
(1) Spread inflation: the stored training matrices are arcsinh((r - med) / IQR), so sinh() recovers
    z = (r - med) / IQR exactly (up to float32). SD(z) * 1.349 is the standard deviation relative to the
    IQR-based scale IQR / 1.349 (equal to one for normal data). 67 real-label entities, 10 detectors.
    Columns whose IQR was zero (fallback to SD) are detected by IQR(z) != 1 and reported separately.
(2) Constant test scores under clipping: counts from clip_effect.pkl (a35_clip_effect.py / a36_clip_summary.py),
    where the earlier detector code clipped normalized scores at 1.2.
(3) Absolute cut-off vs. rank-based trim: decode 100,000 samples of the initial CMA-ES distribution
    N(0, 0.5^2 I), M = 10, with softmax followed by (a) zeroing weights <= 0.5 / k (k = 5, i.e. 1 / M) and
    (b) keeping the k largest; report the distribution of the ensemble size.
Run from CMA-AD/experiments, pinned."""
import sys, glob
sys.path.insert(0, '../analysis'); sys.path.insert(0, '..'); sys.path.insert(0, '.')
from common import *
import warnings; warnings.filterwarnings('ignore')

A = '../analysis/'
DET = ['LOF', 'KNN', 'CBLOF', 'IFOREST', 'RM', 'RNN', 'AUTOENCODER', 'HBOS', 'LODA', 'MCD']

print('== (1) spread inflation on the training split (thesis real-label pool 20261008-231242, linear / exact PR-AUC, seed 1) ==')
import json
RUNS = {}
for rid in json.load(open('pools/20261008-231242-pool/manifest.json'))['runs']:
    if '-linear-pr_auc' not in rid: continue
    sp = json.load(open(f'runs/{rid}/spec.json'))
    if sp.get('seed') == 1 and sp.get('real_label_split'): RUNS[sp['entity']] = rid
rows, nconst = [], []
for e, rid in sorted(RUNS.items()):
    z = np.load(glob.glob(f"runs/{rid}/telemetry/**/*.npz", recursive=True)[0])
    S = z['base_model_predictions_train'].astype(np.float64); Z = np.sinh(S)
    nconst.append(int((z['base_model_predictions_test'].astype(np.float64).std(0) < 1e-12).sum()))
    for j, d in enumerate(DET):
        q1, q3 = np.percentile(Z[:, j], [25, 75])
        rows.append(dict(entity=e, det=d, iqr_z=q3 - q1, ratio=1.349 * Z[:, j].std()))
r = pd.DataFrame(rows)
print('constant detector columns on the test split in this pool (no clip, arcsinh): %d of %d' % (sum(nconst), 10 * len(nconst)))
ok = r[np.isclose(r.iqr_z, 1.0, atol=1e-3)]
print('entities %d | detector-entity columns %d | IQR > 0 (ratio defined) %d | IQR = 0 fallback %d'
      % (r.entity.nunique(), len(r), len(ok), len(r) - len(ok)))
print('SD / (IQR/1.349): median %.2f | 90th pct %.1f | max %.0f' % (ok.ratio.median(), ok.ratio.quantile(0.9), ok.ratio.max()))
for c in (10, 100, 1000):
    s = ok[ok.ratio > c]
    print(f'  ratio > {c:>4}: {len(s):>3} columns, {s.det.nunique()} detectors ({", ".join(sorted(s.det.unique()))}), {s.entity.nunique()} entities')
print('per detector, max ratio:', ok.groupby('det').ratio.max().round(0).astype(int).to_dict())
r.to_pickle(A + 'a93_spread.pkl')

print('\n== (2) constant test scores with the detectors\' clip at 1.2 (clip_effect.pkl) ==')
t = pd.read_pickle(A + 'clip_effect.pkl')
print('entities %d | detector-entity pairs %d | constant on test with clip: %d pairs on %d entities | without clip: 0 by construction check: %d'
      % (t.entity.nunique(), len(t), t.const.sum(), t[t.const == 1].entity.nunique(), int((t.raw_max <= -np.inf).sum())))
print('per detector:', {k: int(v) for k, v in t.groupby('det').const.sum().items() if v})

print('\n== (3) ensemble size under the initial distribution, M = 10, k = 5, sigma0 = 0.5 ==')
rng = np.random.default_rng(0); M, k, n = 10, 5, 100_000
X = rng.normal(0, 0.5, (n, M)); P = np.exp(X); P /= P.sum(1, keepdims=True)
cut = (P > 0.5 / k).sum(1)
top = np.minimum((P > 0).sum(1), k)
print('cut-off 0.5/k = %.2f (= 1/M)' % (0.5 / k))
for s in range(0, M + 1):
    if (cut == s).any() or (top == s).any():
        print(f'  size {s:>2}: absolute cut-off {100 * (cut == s).mean():5.1f} %  | rank-based trim {100 * (top == s).mean():5.1f} %')
print('absolute cut-off: mean size %.2f, share with size <= 1 %.1f %%, share with size > 3 %.1f %%'
      % (cut.mean(), 100 * (cut <= 1).mean(), 100 * (cut > 3).mean()))
print('absolute cut-off: share with size > k = %d: %.1f %% | sizes observed %d to %d | the mean m0 itself: %d of %d weights above the cut-off'
      % (k, 100 * (cut > k).mean(), cut.min(), cut.max(), int((np.full(M, 1 / M) > 0.5 / k).sum()), M))

print('\n== (1b) plain ratio SD / IQR on the training split (same columns as (1)) ==')
ok = ok.assign(sd_iqr=ok.ratio / 1.349)
for c in (10, 100):
    s = ok[ok.sd_iqr > c]
    print(f'  SD > {c:>3} x IQR: {len(s):>3} of {len(ok)} columns, {s.det.nunique()} detectors, {s.entity.nunique()} entities')
