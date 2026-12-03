# Provenance of the thesis numbers

Every number in the thesis comes from a script in `analysis/` and the log it writes (`a48_thesis_real.py` →
`a48.log`). Paths are relative to the repository root; the scripts run from `experiments/`.

The assignment of logs to the sections of the thesis is `provenance/plan.txt`. `provenance/check_sections.py` checks
that every decimal number and percentage of a section appears, at the thesis precision, in one of the logs assigned to
it. On the submitted thesis it matches 900 of 920 numbers (`provenance/check_full_20261203.log`); the remaining ones are
not results (software versions, layout widths, interval levels, design constants such as the speed-up range of the
injection table). `provenance/check_integers.py` does the same for integers (`provenance/check_full_int_20261203.log`).

## 1. Data sources

| Study | Pool | Entities | Base script | Cached output |
|---|---|---|---|---|
| Real labels | `experiments/pools/20261008-231242-pool` | 67 | `a48_thesis_real.py` | `thesis_real.pkl` (run table `t`, score matrices `ref`, per-detector train/test PR-AUC), `traj_entity_v2.pkl` |
| Real labels, float64 scores | score cache on disk | 67 | `ref64.py` | `ref64.pkl` |
| Proxy labels (held-out injection) | `experiments/pools/20261010-075221-pool`, config `run_configs/bias_study_holdout.csv` | 120 | `a50_thesis_injection.py` | `thesis_injection_chain.pkl` |
| Proxy labels, baselines on the AP surrogate | same pool, CMA-ES telemetry | 120 | `a51_proxy_aligned_baselines.py` | `proxy_aligned.pkl` |
| Multi-copy (held-out injection) | `experiments/pools/20261023-154649-pool`, config `run_configs/multicopy_holdout.csv` (written by `build_multicopy_holdout_grid.py`) | 120 | `a63_multicopy.py` | — (reads the pools directly) |
| Injected labels, all fitness functions and encodings | `experiments/pools/20261031-holdout-multiobjective` (+ `-resume`), config `run_configs/proxy_holdout_multiobjective.csv` | 120 | `a81_mo_injection.py --ga` | `a81_mo.pkl` |
| Injected labels, GA-Ens with exact PR-AUC | `experiments/pools/20261101-holdout-ga-prauc`, config `run_configs/holdout_ga_prauc.csv` | 120 | `a81_mo_injection.py --ga` | `a81_mo.pkl` |
| Injection rate | `experiments/pools/20261120-inject-rate-sweep` (`build_inject_rate_sweep_grid.py`) | 120 | `a90_inject_rate_sweep.py` | — |
| Reference points (oracle, random detector, Globally Best, gap closure G) | real-label and proxy-label pools, `ref64.pkl`, `proxy_aligned.pkl` | 67 / 120 | `a64_reference_points.py` | `a64_detector_quality.pkl` (single-detector test VUS-PR and PR-AUC per entity) |

Every real-label analysis reads `thesis_real.pkl`, either directly or through `analysis/newref.py` (the v2 scripts).
Every proxy-label analysis reads the pool of 20261010.

## 2. Order to regenerate

All scripts run from `experiments/`, pinned:

```
cd experiments
P="taskset -c 0-3 env OMP_NUM_THREADS=1 ../.venv/bin/python"
A=../analysis
# real labels
$P $A/a48_thesis_real.py            > $A/a48.log 2>&1     # from experiments; writes thesis_real.pkl
$P $A/ref64.py                                                 # writes ref64.pkl
$P $A/a49_thesis_oracle.py          > $A/a49.log 2>&1     # from experiments
$P $A/a52_objective_reflection.py   > $A/a52.log 2>&1     # from experiments
$P $A/a51_transfer_diag_v2.py       > $A/a51_transfer_diag_v2.log 2>&1
$P $A/a52_prequential_v2.py         > $A/a52_prequential_v2.log 2>&1
$P $A/a53_labelfree_v2.py           > $A/a53_labelfree_v2.log 2>&1
$P $A/a54_cross_series_v2.py        > $A/a54_cross_series_v2.log 2>&1
$P $A/a53_per_source.py             > $A/a53.log 2>&1     # also rewrites figures/results_per_source.pdf
$P $A/a56_source_robustness.py      > $A/a56.log 2>&1     # never writes figures
$P $A/a57_efficiency_matched.py     > $A/a57.log 2>&1
$P $A/a58a_proxy_train_lengths.py   > $A/a58a.log 2>&1    # writes proxy_train_lengths.pkl
$P $A/a58_dataset_table.py          > $A/a58.log 2>&1     # from experiments
$P $A/a59_tie_order.py              > $A/a59.log 2>&1
$P $A/a60_frozen_threshold.py       > $A/a60.log 2>&1     # from experiments
$P $A/a61_weight_profile.py         > $A/a61.log 2>&1
$P $A/a62_ga_failures.py            > $A/a62.log 2>&1
$P $A/make_case_study.py            > $A/case_study.log 2>&1   # add --figure to rewrite the figure
$P $A/make_thesis_figures_v2.py                                # forest and convergence figures
# proxy labels
$P $A/a50_thesis_injection.py       > $A/a50.log 2>&1     # from experiments
$P $A/a51_proxy_aligned_baselines.py > $A/a51.log 2>&1    # from experiments, about 5 h on 4 cores
$P $A/a54_proxy_aligned_tables.py   > $A/a54.log 2>&1     # from experiments
$P $A/a55_ap_surrogate_spread.py    > $A/a55.log 2>&1     # from experiments
# reference points and multi-copy (after a48, ref64, a51)
$P $A/a64_reference_points.py       > $A/a64.log 2>&1     # from experiments; writes a64_detector_quality.pkl
$P $A/a63_multicopy.py pools/20261023-154649-pool > $A/a63.log 2>&1   # from experiments; needs a64_detector_quality.pkl
```
Both logs are written without the loguru INFO lines of the imported pipeline modules (`| grep -v "| INFO\|base dir\|config_path"`).

`a13.log` is printed from the stored `synthetic_cases.pkl` and is not regenerated. `a13_synthetic_cases.py` reruns the
optimizer on 6 cores; rerunning it needs `n_jobs=4`.

`a58a_proxy_train_lengths.py` (`a58a.log`) writes `proxy_train_lengths.pkl`, the full training lengths of the
injected-label entities used by `a58_dataset_table.py` (Table 5.2). Three scripts take arguments: `a63_multicopy.py
pools/20261023-154649-pool`, `a81_mo_injection.py --ga` and `a82_mo_tables.py --ga`.
