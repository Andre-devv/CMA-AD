"""Assembles the bias-study grid CSV from experiments/bias_study_protocol.json:
fixed entity sets across 6 dataset families (SKAB/SMD/UCR-Ind plus the
TSB-AD-M/WADI/SWAT entities added 2026-09-21 to match the real-label study's
67 entities -- see bias_study_protocol.json's entity_sets_note), >=5 seeds,
GA-RF in every cell, the existing max_weight_share cap as an anti-concentration
control, plus null-control baseline rows.

Per (dataset, injection_mode, seed): CMA-ES linear, CMA-ES threshold,
CMA-ES linear+cap, CMA-ES threshold+cap, GA-RF, naive best_single,
greedy_forward, zero_iter_linear, zero_iter_threshold, random_k_subset --
all all_entities=True (Job Pool fans out per entity; discover_entities()
scopes this to exactly the entities with trained models for the requested
detectors, so no explicit entity column is needed even for the newly added
TSB-AD-M/WADI/SWAT families). Every naive row is also re-run per seed (their
train-threshold selection, or subset draw, depends on the seeded injected
labels too, so a fair comparison needs the same seed sweep as CMA-ES/GA-RF).

Writes one combined CSV (not one file per dataset -- see
bias_study_protocol.json's _note for launch status). This only writes the
CSV file; it does not launch anything.

Usage:
    python experiments/build_bias_study_grid.py
"""
import csv
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
PROTOCOL_PATH = os.path.join(HERE, 'bias_study_protocol.json')
OUT_PATH = os.path.join(HERE, 'run_configs', 'bias_study.csv')

HEADER = [
    'run_id', 'mode', 'dataset', 'all_entities', 'entity',
    'config', 'fitness', 'gate_beta', 'maxiter', 'seed_base',
    'inject_rate_multiplier', 'baseline_type', 'detectors', 'status',
    'bound_tau', 'tau_bound_percentile', 'continuous', 'inject_mode',
    'max_weight_share',
    # ga_baseline-only
    'meta_model_type', 'population_size', 'generations', 'mutation_rate',
    'f1_metric', 'fitness_metric', 'use_val_threshold', 'val_fraction',
]


def cmaes_row(ds, im, seed, config, detectors, cap=None):
    linear = config == 'linear'
    tag = f"{config}{'+cap' if cap else ''}"
    row = {
        'run_id': f'BIAS-{ds}-{im}-s{seed}-{tag}',
        'mode': 'dataset', 'dataset': ds, 'all_entities': 'True', 'entity': '',
        'config': config, 'fitness': 'ap',
        'gate_beta': '' if linear else '10.0',
        'maxiter': '200' if linear else '400',
        'seed_base': str(seed), 'inject_rate_multiplier': '1.0', 'baseline_type': '',
        'detectors': detectors, 'status': 'ready',
        'bound_tau': '' if linear else 'True',
        'tau_bound_percentile': '' if linear else '15-85',
        'continuous': 'True', 'inject_mode': im,
        'max_weight_share': str(cap) if cap else '',
    }
    return row


def garf_row(ds, im, seed, detectors):
    return {
        'run_id': f'BIAS-{ds}-{im}-s{seed}-garf',
        'mode': 'ga_baseline', 'dataset': ds, 'all_entities': 'True', 'entity': '',
        'config': '', 'fitness': '', 'gate_beta': '', 'maxiter': '',
        'seed_base': str(seed), 'inject_rate_multiplier': '1.0', 'baseline_type': '',
        'detectors': detectors, 'status': 'ready',
        'bound_tau': '', 'tau_bound_percentile': '', 'continuous': '', 'inject_mode': im,
        'max_weight_share': '',
        'meta_model_type': 'rf', 'population_size': '20', 'generations': '20',
        'mutation_rate': '0.1', 'f1_metric': 'composite', 'fitness_metric': 'ap',
        'use_val_threshold': 'True', 'val_fraction': '0.2',
    }


def naive_row(ds, im, seed, baseline_type, detectors):
    return {
        'run_id': f'BIAS-{ds}-{im}-s{seed}-{baseline_type}',
        'mode': 'naive_baseline', 'dataset': ds, 'all_entities': 'True', 'entity': '',
        'config': '', 'fitness': '', 'gate_beta': '', 'maxiter': '',
        'seed_base': str(seed), 'inject_rate_multiplier': '1.0', 'baseline_type': baseline_type,
        'detectors': detectors, 'status': 'ready',
        'bound_tau': '', 'tau_bound_percentile': '', 'continuous': '', 'inject_mode': im,
        'max_weight_share': '',
    }


def main():
    protocol = json.load(open(PROTOCOL_PATH))
    detectors = ';'.join(protocol['detectors'])
    injection_modes = protocol['injection_modes']
    seeds = protocol['seeds']['values']
    cap = protocol['max_weight_share_cap']['value']

    all_rows = []
    for ds in protocol['entity_sets']:
        rows = []
        for im in injection_modes:
            for seed in seeds:
                rows.append(cmaes_row(ds, im, seed, 'linear', detectors))
                rows.append(cmaes_row(ds, im, seed, 'threshold', detectors))
                rows.append(cmaes_row(ds, im, seed, 'linear', detectors, cap=cap))
                rows.append(cmaes_row(ds, im, seed, 'threshold', detectors, cap=cap))
                rows.append(garf_row(ds, im, seed, detectors))
                rows.append(naive_row(ds, im, seed, 'best_single', detectors))
                rows.append(naive_row(ds, im, seed, 'greedy_forward', detectors))
                # Null controls -- naive_baseline rows, same pipeline/pool as
                # everything else. zero_iter_* don't depend on the row's
                # seed_base (x0() is deterministic given the config);
                # random_k_subset's subset draw uses seed_base as its seed,
                # so the grid's own 5-seed sweep supplies "several seeds"
                # for it rather than an internal loop.
                rows.append(naive_row(ds, im, seed, 'zero_iter_linear', detectors))
                rows.append(naive_row(ds, im, seed, 'zero_iter_threshold', detectors))
                rows.append(naive_row(ds, im, seed, 'random_k_subset', detectors))
                rows.append(naive_row(ds, im, seed, 'uniform', detectors))
        n_entities = len(protocol['entity_sets'][ds])
        print(f"{ds}: {len(rows)} grid rows x {n_entities} entities = "
              f"{len(rows) * n_entities} entity-jobs")
        all_rows.extend(rows)

    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(all_rows)
    print(f"\n{OUT_PATH}: {len(all_rows)} total grid rows across "
          f"{len(protocol['entity_sets'])} datasets")


if __name__ == '__main__':
    main()
