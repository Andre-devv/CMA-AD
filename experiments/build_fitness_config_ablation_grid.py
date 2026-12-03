"""Builds the fitness x config ablation grid for the real-label ceiling
experiment: every combination of CMA-ES's three encodings (cma_es/config.py's
Config A/B/C -- 'linear', 'threshold', 'polynomial') against four fitness
objectives (cma_es/fitness.py's make_fitness -- 'f1', 'profiled_sigmoid_f1',
'ap', 'range_pr_auc'), on the exact same entity/seed pool as
experiments/real_label_protocol.json (real_label_split=True, no injection).

CMA-ES only -- GA-RF and the naive baselines don't have a "fitness x config"
axis to ablate, and are already covered by the main real-label pool
(experiments/run_configs/real_label_multidataset.csv). All three configs are
included even though linear+ap duplicates that pool's cmaes_linear arm
exactly: without it, linear only appears at one fitness value, and an
encoding effect can't be told apart from a fitness effect. Detector scores
are cache-hit, so the marginal cost of the duplicate cell is just the
CMA-ES search loop, not detector inference.

Per-config hyperparameters follow this codebase's own established
conventions rather than one-off choices:
  - linear:     maxiter=200, continuous=True (build_real_label_grid.py /
                build_bias_study_grid.py's cmaes_row, linear branch).
  - threshold:  maxiter=400, continuous=True, bound_tau=True, gate_beta=10.0
                (build_bias_study_grid.py's cmaes_row, non-linear branch).
                tau_bound_percentile is left unset -- cmaes_kwargs' own
                default (15, 85) is exactly the established band, no need
                to pass it through explicitly.
  - polynomial: maxiter=400, l1_lambda=0.02 (experiments/run_configs/
                smd_core_ext.csv's CORE-EXT-polynomial-* rows). two_stage
                left unset so cmaes_ensemble's own default applies (True
                for config='polynomial' -- see cma_es/ensemble.py).

Usage:
    python experiments/build_fitness_config_ablation_grid.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_PATH = os.path.join(HERE, 'real_label_protocol.json')
OUT_PATH = os.path.join(HERE, 'run_configs', 'real_label_fitness_config_ablation.csv')

CONFIGS = ('linear', 'threshold', 'polynomial')
FITNESSES = ('f1', 'profiled_sigmoid_f1', 'ap', 'range_pr_auc')


def _entity_dataset(entity, default_dataset):
    if entity.startswith('wadi-'):
        return 'WADI'
    if entity.startswith('swat-'):
        return 'SWAT'
    return default_dataset


HEADER = [
    'run_id', 'mode', 'dataset', 'all_entities', 'entity', 'real_label_split',
    'config', 'fitness', 'maxiter', 'continuous', 'seed_base',
    'l1_lambda', 'gate_beta', 'bound_tau',
    'detectors', 'status', 'threshold_policy',
]


def row(entity, seed, config, fitness, ds, detectors, threshold_policy):
    r = {
        'run_id': f'ABLATE-{entity}-s{seed}-{config}-{fitness}',
        'mode': 'dataset', 'dataset': ds,
        'all_entities': 'False', 'entity': entity, 'real_label_split': 'True',
        'config': config, 'fitness': fitness,
        'maxiter': '', 'continuous': '', 'seed_base': str(seed),
        'l1_lambda': '', 'gate_beta': '', 'bound_tau': '',
        'detectors': detectors, 'status': 'ready',
        'threshold_policy': threshold_policy,
    }
    if config == 'linear':
        r['maxiter'] = '200'
        r['continuous'] = 'True'
    elif config == 'threshold':
        r['maxiter'] = '400'
        r['continuous'] = 'True'
        r['bound_tau'] = 'True'
        r['gate_beta'] = '10.0'
    elif config == 'polynomial':
        r['maxiter'] = '400'
        r['l1_lambda'] = '0.02'
    else:
        raise ValueError(config)
    return r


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
            for config in CONFIGS:
                for fitness in FITNESSES:
                    rows.append(row(entity, seed, config, fitness, entity_ds, detectors, threshold_policy))

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT_PATH}: {len(rows)} rows "
          f"({len(entities)} entities x {len(seeds)} seeds x "
          f"{len(CONFIGS)} configs x {len(FITNESSES)} fitness objectives)")


if __name__ == '__main__':
    main()
