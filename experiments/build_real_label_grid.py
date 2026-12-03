"""Builds the real-label ceiling experiment's CSV grid from
experiments/real_label_protocol.json: one row per (entity, seed, arm), each
with real_label_split=True so run_experiment.py::load_dataset_and_models
fits/evals on a chronological split of the entity's own real labels instead
of the normal injected train / real test split -- see
experiments/real_label_split.py.

Unlike build_bias_study_grid.py, entities are listed explicitly (not
all_entities=True): the entity set is a stratified sample of TSB-AD-M
(experiments/tsb_ad_m_real_label_entities.json) plus the wadi-*/swat-*
chunk-entities (experiments/wadi_swat_real_label_entities.json, real iTrust
ICS attack data) -- not "every entity discovered for this dataset".
_entity_dataset() infers each row's dataset from the entity name prefix, so
TSB-AD-M and WADI/SWaT rows coexist in one grid.

This only writes a CSV file -- it does not launch anything, and it does
not train any detectors. Base detectors for these entities must be trained
first (they're used unchanged; only the ensemble-fitting split changes):

    python train_detectors.py --dataset TSB-AD-M \\
        --entity <comma-separated entities from tsb_ad_m_real_label_entities.json> \\
        --workers 8
    python train_detectors.py --dataset WADI --entity wadi-01,wadi-02,... --workers 4
    python train_detectors.py --dataset SWAT --entity swat-01,swat-02,... --workers 4

Usage:
    python experiments/build_real_label_grid.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_PATH = os.path.join(HERE, 'real_label_protocol.json')
OUT_PATH = os.path.join(HERE, 'run_configs', 'real_label_multidataset.csv')

# random_k_subset gets 30 draws/entity instead of the shared 5 seeds --
# see its own comment at the call site.
RANDOM_K_SUBSET_SEEDS = list(range(1, 31))

HEADER = [
    'run_id', 'mode', 'dataset', 'all_entities', 'entity', 'real_label_split',
    'config', 'fitness', 'maxiter', 'continuous', 'seed_base', 'baseline_type',
    'detectors', 'status', 'threshold_policy', 'max_weight_share',
    # ga_baseline-only
    'meta_model_type', 'population_size', 'generations', 'mutation_rate',
    'f1_metric', 'fitness_metric', 'use_val_threshold', 'val_fraction',
]

# WADI/SWaT chunks use their own loader and trained_models/<DATASET>/ folder;
# the dataset is inferred from the 'wadi-'/'swat-' entity prefix.
def _entity_dataset(entity, default_dataset):
    if entity.startswith('wadi-'):
        return 'WADI'
    if entity.startswith('swat-'):
        return 'SWAT'
    return default_dataset


def base_row(run_id, mode, ds, entity, seed, detectors, threshold_policy):
    return {
        'run_id': run_id, 'mode': mode, 'dataset': ds,
        'all_entities': 'False', 'entity': entity, 'real_label_split': 'True',
        'config': '', 'fitness': '', 'maxiter': '', 'continuous': '',
        'seed_base': str(seed), 'baseline_type': '',
        'detectors': detectors, 'status': 'ready',
        'threshold_policy': threshold_policy, 'max_weight_share': '',
        'meta_model_type': '', 'population_size': '', 'generations': '',
        'mutation_rate': '', 'f1_metric': '', 'fitness_metric': '',
        'use_val_threshold': '', 'val_fraction': '',
    }


def main():
    protocol = json.load(open(PROTOCOL_PATH))
    ds = protocol['dataset']
    detectors = ';'.join(protocol['detectors'])
    seeds = protocol['seeds']['values']
    entities = protocol['entities']
    arms = protocol['arms']
    threshold_policy = protocol.get('threshold_policy', 'pot_clean')

    rows = []
    for entity in entities:
        entity_ds = _entity_dataset(entity, ds)
        for seed in seeds:
            row = base_row(f'RLABEL-{entity}-s{seed}-cmaes', 'dataset', entity_ds, entity, seed, detectors, threshold_policy)
            row['config'] = arms['cmaes_linear']['config']
            row['fitness'] = arms['cmaes_linear']['fitness']
            # Same settings as build_bias_study_grid.py's linear rows (maxiter 200,
            # continuous); the cmaes_kwargs defaults would differ.
            row['maxiter'] = '200'
            row['continuous'] = 'True'
            rows.append(row)

            row = base_row(f'RLABEL-{entity}-s{seed}-cmaes-capped', 'dataset', entity_ds, entity, seed, detectors, threshold_policy)
            row['config'] = arms['cmaes_linear_capped']['config']
            row['fitness'] = arms['cmaes_linear_capped']['fitness']
            row['maxiter'] = '200'
            row['continuous'] = 'True'
            row['max_weight_share'] = str(arms['cmaes_linear_capped']['max_weight_share'])
            rows.append(row)

            row = base_row(f'RLABEL-{entity}-s{seed}-cmaes-100evals', 'dataset', entity_ds, entity, seed, detectors, threshold_policy)
            row['config'] = arms['cmaes_linear_100evals']['config']
            row['fitness'] = arms['cmaes_linear_100evals']['fitness']
            row['maxiter'] = str(arms['cmaes_linear_100evals']['maxiter'])
            row['continuous'] = 'True'
            rows.append(row)

            row = base_row(f'RLABEL-{entity}-s{seed}-garf', 'ga_baseline', entity_ds, entity, seed, detectors, threshold_policy)
            row['meta_model_type'] = arms['ga_rf']['meta_model_type']
            row['fitness_metric'] = arms['ga_rf']['fitness_metric']
            row['population_size'] = '20'
            row['generations'] = '20'
            row['mutation_rate'] = '0.1'
            row['f1_metric'] = 'composite'
            row['use_val_threshold'] = 'True'
            row['val_fraction'] = '0.2'
            rows.append(row)

            for arm_name in ('zero_iter_linear', 'zero_iter_threshold',
                             'best_single', 'greedy_forward', 'uniform'):
                row = base_row(f'RLABEL-{entity}-s{seed}-{arm_name}', 'naive_baseline', entity_ds, entity, seed, detectors, threshold_policy)
                row['baseline_type'] = arms[arm_name]['baseline_type']
                rows.append(row)

        # random_k_subset draws one 5-of-10 subset per seed (252 possible), so it
        # gets a wider seed range than the other arms.
        for seed in RANDOM_K_SUBSET_SEEDS:
            row = base_row(f'RLABEL-{entity}-s{seed}-random_k_subset', 'naive_baseline', entity_ds, entity, seed, detectors, threshold_policy)
            row['baseline_type'] = arms['random_k_subset']['baseline_type']
            rows.append(row)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT_PATH}: {len(rows)} rows "
          f"({len(entities)} entities x {len(seeds)} seeds x 9 arms, "
          f"plus random_k_subset at {len(RANDOM_K_SUBSET_SEEDS)} seeds/entity)")


if __name__ == '__main__':
    main()
