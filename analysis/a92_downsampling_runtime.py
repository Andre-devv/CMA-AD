"""Cost of downsampling by 10: time of one fitness evaluation and of the final VUS-PR evaluation on the
downsampled and on the raw series, with the thesis code (cma_es.fitness.make_fitness, shared.metrics.get_range_vus_roc
with estimate_buffer_length as in cma_es.ensemble). Two entities per dataset (shortest and longest test split of the
140 thesis entities, from a91_downsampling_labels.pkl). The score vector is a stand-in (labels plus Gaussian noise);
the cost depends on the length and the label pattern, not on the score values. A CMA-ES run is 2,000 fitness
evaluations (lambda = 10, 200 generations). Detector training and scoring at full resolution are not included.
Run from CMA-AD/experiments, pinned."""
import sys, time, os
sys.path.insert(0, '..'); sys.path.insert(0, '.')
import numpy as np, pandas as pd, warnings, yaml; warnings.filterwarnings('ignore')
from shared.datasets.load import load_data
from shared.metrics import get_range_vus_roc
from cma_es.fitness import make_fitness, _minmax, estimate_buffer_length

A = '../analysis/'
DATA = os.path.join('..', yaml.safe_load(open('../shared/Configs/config.yml'))['dataset_path'])
t = pd.read_pickle(A + 'a91_downsampling_labels.pkl')
pick = pd.concat([g.nsmallest(1, 'n_raw') for _, g in t.groupby('ds')] + [g.nlargest(1, 'n_raw') for _, g in t.groupby('ds')]).drop_duplicates('entity')
FIT = ['pr_auc', 'ap', 'profiled_sigmoid_f1']


def timeit(fn, reps):
    best = np.inf
    for _ in range(reps):
        s = time.perf_counter(); fn(); best = min(best, time.perf_counter() - s)
    return best


rows = []
rng = np.random.default_rng(0)
for r in pick.itertuples():
    out = dict(ds=r.ds, entity=r.entity)
    for tag, dsf in (('ds', 10), ('raw', None)):
        d = load_data(dataset=r.ds, group='test', entities=r.entity, downsampling=dsf, min_length=256, root_dir=DATA, normalize=True, verbose=False)
        y = d.entities[0].labels.ravel().astype(int); Y = np.asarray(d.entities[0].Y, dtype=np.float64)
        s = y + rng.normal(0, 1, y.size)
        out[f'n_{tag}'] = y.size
        for f in FIT:
            fn = make_fitness(f); out[f'{f}_{tag}'] = timeit(lambda: fn(s, y), 5 if y.size < 50000 else 2)
        w = estimate_buffer_length(Y); out[f'win_{tag}'] = w
        out[f'vus_{tag}'] = timeit(lambda: get_range_vus_roc(_minmax(s), y, w), 1)
    rows.append(out); print({k: (round(v, 4) if isinstance(v, float) else v) for k, v in out.items()}, flush=True)

T = pd.DataFrame(rows); T.to_pickle(A + 'a92_downsampling_runtime.pkl')
print('\n== seconds; CMA-ES run = 2,000 fitness evaluations ==')
for f in FIT:
    T[f'run_{f}_ds'] = 2000 * T[f'{f}_ds']; T[f'run_{f}_raw'] = 2000 * T[f'{f}_raw']
    print(f'  {f:<20} one run: downsampled median {T[f"run_{f}_ds"].median():8.1f} s (max {T[f"run_{f}_ds"].max():8.1f}) | raw median {T[f"run_{f}_raw"].median():9.1f} s (max {T[f"run_{f}_raw"].max():9.1f}) | ratio median {(T[f"{f}_raw"] / T[f"{f}_ds"]).median():6.1f}')
print(f'  VUS-PR evaluation  : downsampled median {T.vus_ds.median():.2f} s (max {T.vus_ds.max():.2f}) | raw median {T.vus_raw.median():.2f} s (max {T.vus_raw.max():.2f}) | ratio median {(T.vus_raw / T.vus_ds).median():.1f}')
print(T[['ds', 'entity', 'n_ds', 'n_raw', 'win_ds', 'win_raw', 'run_pr_auc_ds', 'run_pr_auc_raw', 'vus_ds', 'vus_raw']].round(2).to_string(index=False))
