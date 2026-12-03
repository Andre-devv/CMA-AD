<div align="center">

# CMA-AD

**CMA-ES weighted ensembles for time-series anomaly detection**

Code, experiment configurations and analysis of the master thesis<br>
*Solving Model Selection in Time-Series Anomaly Detection via CMA-ES Weighted Ensembles*<br>
TU Berlin · Fachgebiet Informationsintegration und Datenaufbereitung · 2026

![Python 3.11](https://img.shields.io/badge/python-3.11-blue)
![License Apache 2.0](https://img.shields.io/badge/license-Apache%202.0-green)

**[Thesis archive on Google Drive](https://drive.google.com/drive/folders/1Jm8dgdfhxUQZsH90jX6zQG6h7c95jiiA?usp=sharing)** · datasets, trained detectors, stored runs, score matrices

</div>

---

## About

CMA-ES learns the weights of an ensemble of ten anomaly detectors. It searches
a weight vector, a top-k softmax turns it into sparse weights, and the weighted
sum of the detector scores is rated by exact PR-AUC on training labels. The
module plugs into RAMSeS (Abdelmaksoud et al., 2026) as an alternative to its
genetic ensemble (GA-Ens) and is evaluated with real training labels
(67 series) and with injected anomalies (120 series).

| Real labels, test VUS-PR | |
|---|---|
| CMA-ES | **0.423** |
| Greedy selection with replacement | 0.420 |
| Uniform average | 0.375 |
| Best single detector | 0.373 |
| GA-Ens (its 48 fittable series) | 0.375 (CMA-ES there: 0.435) |

With injected labels CMA-ES falls below the uniform average (0.373 against
0.389): the labels, not the optimizer, limit a learned ensemble.

```mermaid
flowchart LR
    A[Time series<br>train / test split] --> B[Detector pool<br>10 pretrained detectors]
    B --> C[Score standardization<br>arcsinh of median / IQR]
    C --> D
    subgraph D[CMA-ES search on the training split]
        direction TB
        D1[sample λ = 10 candidates x] --> D2[top-k softmax decoding<br>x → sparse weights w, k = 5]
        D2 --> D3[weighted sum of scores]
        D3 --> D4[fitness: exact PR-AUC<br>against training labels]
        D4 -->|rank, update m, σ, C| D1
    end
    D --> E[best weights w*]
    E --> F[Test split<br>VUS-PR, PR-AUC, F1]
```

## Setup

Requires **Python 3.11** (e.g. via `uv venv -p 3.11 .venv` or conda if
`python3.11` is missing). `requirements.txt` pins the complete environment.
Tested on Linux x86-64 in a clean `python:3.11` container.

```bash
git clone https://github.com/Andre-devv/CMA-AD.git
cd CMA-AD
python3.11 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

> [!NOTE]
> No GPU is needed. On Linux, `pip install torch==2.5.1` pulls the large CUDA
> build by default; for a smaller CPU-only install, run
> `pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu`
> before `pip install -r requirements.txt`.

Check the installation:

```bash
python -m tests.test_cmaes
```

This runs the CMA-ES unit tests on synthetic scores (no data needed, about two
minutes) and ends with `ALL CHECKS PASSED`.

## Quick start

The optimizer works on any score matrix, without datasets or detectors. Run
from the repository root:

```python
import numpy as np
from cma_es import optimize_ensemble

rng = np.random.default_rng(0)
N, M = 2000, 10
y = np.zeros(N, dtype=int); y[500:520] = 1; y[1500:1530] = 1      # two labeled anomalies
S = rng.normal(size=(N, M)); S[:, 3] += 3 * y; S[:, 7] += 2 * y     # standardized scores of M detectors

S_train, y_train, S_test = S[:1000], y[:1000], S[1000:]
params, encoding, combinator, es, n_evals = optimize_ensemble(S_train, y_train, M, seed=1)
print(np.round(params['w'], 2))        # [0.06 0.08 0.   0.42 0.   0.   0.   0.38 0.   0.07]
scores = combinator.combine(S_test, params)
```

`S` stands in for the scores of ten detectors, of which detectors 3 and 7 react
to the anomalies. CMA-ES fits the weights `w` on the first half and gives these
two most of the weight; `scores` is the ensemble score of the second half.

The defaults are the thesis settings (linear encoding, top-k softmax with
k = round(M/2), exact PR-AUC fitness, σ₀ = 0.5, at most 200 generations).

## Run CMA-ES on a thesis series

Runs the full pipeline on one series of the real-label study, with the
archived detectors: it scores the series with the ten detectors, fits the
CMA-ES weights on the first labeled part and evaluates them on the held-out
rest (about 1.6 GB download, ten seconds).

1. Download `datasets/TSB-AD-M.zip` and `trained_detectors/TSB-AD-M.zip` from
   the [thesis archive](https://drive.google.com/drive/folders/1Jm8dgdfhxUQZsH90jX6zQG6h7c95jiiA?usp=sharing)
   and unzip them in the repository root:

   ```bash
   mkdir -p data trained_models
   unzip -q /path/to/datasets/TSB-AD-M.zip -d data
   unzip -q /path/to/trained_detectors/TSB-AD-M.zip -d trained_models
   ```

2. Write the run specification and run it. A run is a folder with a
   `spec.json` that sets the series, the method and its settings (here the
   thesis CMA-ES: linear encoding, exact PR-AUC fitness, seed 1);
   `run_experiment.py` writes the results to `status.json` in the same folder.

   ```bash
   mkdir -p experiments/runs/demo
   cat > experiments/runs/demo/spec.json <<'EOF'
   {"mode": "dataset", "dataset": "TSB-AD-M", "entity": "171_SWaT_id_1_Sensor_tr_3749_1st_9522",
    "real_label_split": true, "threshold_policy": "composite_f1_train",
    "config": "linear", "fitness": "pr_auc", "continuous": true, "maxiter": 200, "seed": 1,
    "model_instances": ["LOF_1", "KNN_1", "CBLOF_1", "IFOREST_1", "RM_1", "RNN_1",
                        "AUTOENCODER_1", "HBOS_1", "LODA_1", "MCD_1"]}
   EOF
   python experiments/run_experiment.py experiments/runs/demo
   ```

3. Print the test VUS-PR, the test PR-AUC and the learned weights:

   ```bash
   python -c "import json; r = json.load(open('experiments/runs/demo/status.json'))['results']; print(r['vus']['VUS_PR'], r['test_pr_auc'], r['weights'])"
   ```

   Output (the same as the stored thesis run `20261008-231242-linear-pr_auc-261`):

   ```
   0.5312408166628112 0.3327 {'LOF_1': 0.2042, 'KNN_1': 0.2047, 'CBLOF_1': 0.0, 'IFOREST_1': 0.0, 'RM_1': 0.0, 'RNN_1': 0.202, 'AUTOENCODER_1': 0.0, 'HBOS_1': 0.3606, 'LODA_1': 0.0285, 'MCD_1': 0.0}
   ```

Other series, encodings (`threshold`, `polynomial`) and fitness functions
(`f1`, `profiled_sigmoid_f1`, `ap`, `pr_auc`, `range_pr_auc`) work the same way.

## Reproducing the thesis

Every result of the thesis is stored as a run (a folder in `experiments/runs/`
with its `spec.json` and results). The runs of one study form a pool, listed in
`experiments/pools/<pool>/manifest.json`. The analysis scripts read these runs
and compute the thesis numbers. Reproducing therefore has two steps: run a
study again (1) and recompute the numbers from the runs (2).

### Archive

Unzip the parts of the
[thesis archive](https://drive.google.com/drive/folders/1Jm8dgdfhxUQZsH90jX6zQG6h7c95jiiA?usp=sharing)
relative to the repository root:

| Archive folder | Unzip to | Contents |
|---|---|---|
| `datasets/` | `data/` | SKAB, SMD, UCR-Ind, TSB-AD-M |
| `trained_detectors/` | `trained_models/` | trained detectors per dataset; `_proxy_holdout` for the injected-label study |
| `runs/` | `experiments/` | `pools_and_runs.zip` of each study |
| `analysis_cache/` | `analysis/` | intermediate results of the analysis, including the score matrices |

SWaT and WADI (13 of the 67 real-label series) are not redistributed; they are
available from iTrust on request and go to `data/SWAT/`, `data/WADI/`
(`train/`, `test/`, `test_label/`, one `.txt` per chunk `swat-01`…`swat-08`,
`wadi-01`…`wadi-05`). The conversion from the raw iTrust files into these
chunks is not part of this repository.

| Study | Thesis | Stored pool | Archive |
|---|---|---|---|
| Real labels, all methods and ablations | 5.2–5.4, 5.7, 5.8, A.6 | `20261008-231242-pool` | `runs/real_labels` |
| Injected labels, pairwise hinge, cap, threshold | 5.5, 5.6 | `20261010-075221-pool` | `runs/injected_labels_hinge` |
| Injected labels, all fitness functions and encodings | 5.5, 5.6, A.13 | `20261031-holdout-multiobjective` | `runs/injected_labels_all_fitness` |
| Injected labels, GA-Ens with exact PR-AUC | Table 5.8 | `20261101-holdout-ga-prauc` | `runs/injected_labels_all_fitness` |
| Multi-copy input | A.2 | `20261023-154649-pool` | `runs/multicopy` |
| Injection rate | A.5 | `20261120-inject-rate-sweep` | `runs/injection_rate` |

### 1. Re-run a study

The real-label study runs with one command. Each of the 11,055 rows of
`real_label_suite.csv` is one run (method, series, seed); the script writes and
runs all of them on `--workers` processes:

```bash
python experiments/run_real_label_pool.py --csv experiments/run_configs/real_label_suite.csv --pool-id <id> --workers 10   # --limit 3 for a first try
```

The injected-label studies run in two steps. A build script writes one
`spec.json` per run to `experiments/runs/` and the list of these runs to
`experiments/pools/<id>/manifest.json`; it computes nothing. `run_pool.py` then
runs all jobs of that list on `--cores` worker processes and stores the results
in the run folders. `<id>` is any name for the new pool.

```bash
python experiments/build_proxy_holdout_grid.py --pool-id <id> --cores <n>
python experiments/run_pool.py experiments/pools/<id>
```

| Study | Build script |
|---|---|
| Injected labels, pairwise hinge | `build_proxy_holdout_grid.py` |
| Injected labels, all fitness functions | `build_proxy_holdout_multiobjective_grid.py` |
| Injected labels, GA-Ens with exact PR-AUC | `build_holdout_ga_prauc_grid.py` |
| Injection rate | `build_inject_rate_sweep_grid.py` |
| Multi-copy input | `build_multicopy_holdout_grid.py --prepare` (no `--pool-id`/`--cores`; needs `runs/injected_labels_hinge` unzipped; prints the `run_pool.py` command) |

The multi-objective, GA-Ens PR-AUC and injection-rate scripts give the new runs
the same ids as the stored ones and would overwrite them, so run them in a
clone without the unzipped stored runs.

### 2. Recompute the numbers

The scripts in [`analysis/`](analysis) read the stored runs and print the
numbers, tables and figures of the thesis. Run them in the order of
[`analysis/PROVENANCE.md`](analysis/PROVENANCE.md), which maps every number of
the thesis to its script and log; the logs in `analysis/` are the expected
output.

### Detectors

The thesis pool is `LOF_1, KNN_1, CBLOF_1, IFOREST_1, RM_1, RNN_1,
AUTOENCODER_1, HBOS_1, LODA_1, MCD_1`, the first configuration of each grid in
[`hyperparameter_grids.py`](shared/model_training/hyperparameter_grids.py).
Training is only needed without the archive. The scripts train these ten
detectors on the anomaly-free training part of each series and save them to
`trained_models/<dataset>/` (`trained_models/_proxy_holdout/` for the
injected-label study):

```bash
python train_detectors.py --dataset TSB-AD-M --entities-file experiments/tsb_ad_m_real_label_entities.json --workers 8
python train_detectors.py --dataset SWAT --all --workers 8
python train_detectors.py --dataset WADI --all --workers 8
python experiments/train_proxy_holdout.py --workers 8      # injected-label study
```

Exact thesis numbers need the archived detectors: CBLOF, Isolation Forest,
LODA and MCD have no fixed seed, so retrained copies differ slightly (the
other six retrain bit-identically). Delete `.score_cache/` after retraining,
since cached scores are not keyed by the trained weights.

## Repository layout

| Path | Contents | Thesis |
|---|---|---|
| [`cma_es/`](cma_es) | CMA-ES module: encodings, combinators, fitness functions, optimizer, pipeline, anomaly injection | Ch. 4 |
| [`ga_rf/`](ga_rf) | GA-Ens, the genetic ensemble of RAMSeS | 5.1.3 |
| [`naive_baseline/`](naive_baseline) | uniform, random k-subset, zero-iteration, best single, greedy selection | 5.1.3 |
| [`shared/`](shared) | detectors, data loaders, detector training, metrics (VUS-PR) | 5.1.1, 5.1.4 |
| [`experiments/`](experiments) | run worker, pool runner, grid builders, run configurations | Ch. 5 |
| [`analysis/`](analysis) | scripts and logs behind every number, table and figure | Ch. 5, App. |
| [`docs/`](docs) | construction of the real-label dataset | 5.2 |
| [`tests/`](tests) | unit and regression tests | |

## Tests

All tests use synthetic data and need no download:

```bash
for t in tests/test_*.py; do python -m tests.$(basename "$t" .py); done
```

## License and attribution

Apache License 2.0 (see [`LICENSE`](LICENSE)). The detector, data-loading and
training code in `shared/` and the GA-Ens baseline derive from RAMSeS and from
the model-selection code of Goswami et al. (ICLR 2023, Apache-2.0). The VUS
implementation follows TSB-UAD (Paparrizos et al., VLDB 2022).
