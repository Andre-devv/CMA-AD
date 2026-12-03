# The Real-Label Dataset

In the real-label study (thesis Section 5.2) every method fits and evaluates on
an entity's own real labels, split chronologically, without injected anomalies.

## Sources

67 entities from 13 source collections:

| Source | Domain | Entities |
|---|---|---|
| CATSv2 | sensor | 6 |
| Exathlon | facility | 8 |
| GHL | sensor | 8 |
| MITDB | medical | 8 |
| SMD | facility | 8 |
| SVDB | medical | 8 |
| SWaT (from TSB-AD-M) | sensor | 2 |
| LTDB | medical | 3 |
| Daphnet | human activity | 1 |
| GECCO | sensor | 1 |
| PSM | facility | 1 |
| WADI (iTrust) | water distribution | 5 |
| SWaT (iTrust) | water treatment | 8 |

**TSB-AD-M (54 entities).** [`experiments/tsb_ad_m_feasibility.py`](../experiments/tsb_ad_m_feasibility.py)
keeps an entity if, on its raw label column,

- the region after the benchmark's `train_end` has at least two disjoint
  anomaly segments,
- a cut between two of them leaves at least 2,560 raw samples on both sides
  (256 after downsampling by 10, the pipeline's `min_length`), and
- the region before `train_end` is anomaly-free, so the trained detectors can
  be reused unchanged.

Of the 200 entities, 141 admit a split, 119 of them have an anomaly-free
training region and 95 also meet the length bound. These are capped at eight
per source (seed 1), which gives the 54 entities in
[`experiments/tsb_ad_m_real_label_entities.json`](../experiments/tsb_ad_m_real_label_entities.json).

**WADI and SWaT (13 entities).** Each is one long recording of a physical
testbed with real cyberattacks. It is cut into chunks (`wadi-01`…`wadi-05`,
`swat-01`…`swat-08`) around well-separated attack clusters, each with a clean
training prefix, under the same criteria as above
([`experiments/wadi_swat_real_label_entities.json`](../experiments/wadi_swat_real_label_entities.json),
`load_wadi` / `load_swat` in [`shared/datasets/load.py`](../shared/datasets/load.py)).

All entities use the same detector pool, `LOF_1, KNN_1, CBLOF_1, IFOREST_1,
RM_1, RNN_1, AUTOENCODER_1, HBOS_1, LODA_1, MCD_1`.

## Chronological split

The detectors are trained beforehand on each dataset's anomaly-free training
data. The labeled series is then split for fitting and evaluating the
ensemble ([`experiments/real_label_split.py`](../experiments/real_label_split.py)):

```
labeled series
 ├── train_end .. cut_index   fit (CMA-ES weights, GA-Ens selection, baselines)
 └── cut_index .. end         test (evaluation only)
```

`cut_index` is the cut of the feasibility check, so both parts contain real
anomalies and the fit part is never single-class.

## GA-Ens validation fold

GA-Ens also needs a validation fold inside the fit part, so that its random
forest is not scored on the data it was fitted on. The fold is the
chronological tail of the fit part (`val_fraction = 0.2`). If that cut leaves
one side without an anomaly, the nearest valid cut with `val_fraction` in
[0.05, 0.5] is used (`_nearest_nondegenerate_cut` in
[`ga_rf/ensemble_ga.py`](../ga_rf/ensemble_ga.py)); if none exists, GA-Ens raises
`DegenerateHoldoutError` and the entity is excluded for GA-Ens only.

This excludes 19 of the 67 entities, 16 of them with a single anomalous event
in the fit part ([`analysis/a62.log`](../analysis/a62.log)):

```
021_MITDB_id_3, 040_GHL_id_9, 048_GHL_id_17, 053_GHL_id_22,
054_GHL_id_23, 094_SVDB_id_11, 115_PSM_id_1, 138_CATSv2_id_1,
171_SWaT_id_1, 174_Exathlon_id_1, 195_Exathlon_id_22, 200_Exathlon_id_27,
swat-02, swat-06, swat-08, wadi-01, wadi-02, wadi-03, wadi-05
```

GA-Ens comparisons therefore use its 48 entities, paired on the entities where
both methods have a result.
