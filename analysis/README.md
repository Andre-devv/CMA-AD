# Analysis

Scripts that compute the numbers, tables and figures of the thesis from the
stored runs in `experiments/pools/` and `experiments/runs/`.

## Running

Every script runs from `experiments/` and prints its results. The logs in this
folder were written single-threaded and pinned, with the pipeline's INFO lines
filtered out:

```bash
cd experiments
P="taskset -c 0-3 env OMP_NUM_THREADS=1 ../.venv/bin/python"
$P ../analysis/a48_thesis_real.py | grep -v "| INFO\|base dir\|config_path" > ../analysis/a48.log
```

Intermediate results are cached as `.pkl` files in this folder (in the
archive as `analysis_cache/`). The base scripts are `a48_thesis_real.py`
(real labels, `thesis_real.pkl`), `ref64.py` (float64 score matrices,
`ref64.pkl`), `a50_thesis_injection.py` and `a51_proxy_aligned_baselines.py`
(injected labels), `a64_reference_points.py` (reference points) and
`a58a_proxy_train_lengths.py` (training lengths). Section 2 of
[`PROVENANCE.md`](PROVENANCE.md) gives the full order. Three scripts take
arguments: `a63_multicopy.py pools/20261023-154649-pool`, `a81_mo_injection.py --ga`
and `a82_mo_tables.py --ga`. Figures go to `analysis/figures/`.

Shared helpers: `common.py` (paired Wilcoxon test with Holm correction,
bootstrap intervals), `newref.py` (real-label run table) and `a73_harness.py`
(re-runs the optimizer on the stored score matrices).

## Provenance

[`PROVENANCE.md`](PROVENANCE.md) maps every number of the thesis to its script
and log. `provenance/check_sections.py` checks that every decimal and
percentage of a thesis section appears in one of the logs assigned to it in
`provenance/plan.txt`:

```bash
cd experiments
THESIS_DIR=<path to the LaTeX sources> ../.venv/bin/python ../analysis/provenance/check_sections.py ../analysis/provenance/plan.txt
```

On the submitted thesis it matches 900 of 920 numbers
(`provenance/check_full_20261203.log`); the others are not results (software
versions, layout widths, interval levels, design constants).
`provenance/check_integers.py` does the same for integers.
