"""Builds the GA meta-model ablation grid for the real-label ceiling
experiment: GA-Ens's detector-subset search held fixed, sweeping only the
fusion model that turns the selected subset's scores into one combined
score (ga_rf/ensemble_ga.py's meta_model_type -- 'rf', 'lr', 'gbm', 'svm').
Same entity/seed pool and 10-detector pool as real_label_protocol.json
(real_label_split=True, no injection).

SVM cost warning: 'svm' uses SVC(probability=True), which re-runs an
internal cross-validated calibration every GA generation. Measured
directly: ~2-11s on a small entity (N~400) but 472s on a mid-size one
(N~30,000) -- a ~70x gap vs 'lr' on the same entity, roughly 40-45h for
all 67 entities x 5 seeds vs ~40min for 'lr' and ~9-11h each for 'rf'/'gbm'.
Not scoped down here -- launch svm rows separately/subset if the full cost
isn't wanted.

Usage:
    python experiments/build_meta_model_ablation_grid.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_PATH = os.path.join(HERE, 'real_label_protocol.json')
OUT_PATH = os.path.join(HERE, 'run_configs', 'real_label_meta_model_ablation.csv')

META_MODELS = ('rf', 'lr', 'gbm', 'svm')


def _entity_dataset(entity, default_dataset):
    if entity.startswith('wadi-'):
        return 'WADI'
    if entity.startswith('swat-'):
        return 'SWAT'
    return default_dataset


HEADER = [
    'run_id', 'mode', 'dataset', 'all_entities', 'entity', 'real_label_split',
    'seed_base', 'detectors', 'status', 'threshold_policy',
    'meta_model_type', 'population_size', 'generations', 'mutation_rate',
    'f1_metric', 'fitness_metric', 'use_val_threshold', 'val_fraction',
]


def row(entity, seed, meta_model_type, ds, detectors, threshold_policy):
    return {
        'run_id': f'MMABLATE-{entity}-s{seed}-{meta_model_type}',
        'mode': 'ga_baseline', 'dataset': ds,
        'all_entities': 'False', 'entity': entity, 'real_label_split': 'True',
        'seed_base': str(seed), 'detectors': detectors, 'status': 'ready',
        'threshold_policy': threshold_policy,
        'meta_model_type': meta_model_type,
        'population_size': '20', 'generations': '20', 'mutation_rate': '0.1',
        'f1_metric': 'composite', 'fitness_metric': 'ap',
        'use_val_threshold': 'True', 'val_fraction': '0.2',
    }


def main():
    protocol = json.load(open(PROTOCOL_PATH))
    ds = protocol['dataset']
    detectors = ';'.join(protocol['detectors'])
    seeds = protocol['seeds']['values']
    entities = protocol['entities']
    threshold_policy = protocol.get('threshold_policy', 'pot_clean')

    rows = []
    for entity in entities:
        entity_ds = _entity_dataset(entity, ds)
        for seed in seeds:
            for meta_model_type in META_MODELS:
                rows.append(row(entity, seed, meta_model_type, entity_ds, detectors, threshold_policy))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT_PATH}: {len(rows)} rows "
          f"({len(entities)} entities x {len(seeds)} seeds x {len(META_MODELS)} meta-models)")


if __name__ == '__main__':
    main()
