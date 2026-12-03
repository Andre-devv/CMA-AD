"""Naive-baseline grid: best_single and greedy_forward selecting on the same
four fitness functions as real_label_fitness_config_ablation.csv.

Same 67 entities, seed 1 (both baselines are deterministic).

Usage:
    python experiments/build_naive_fitness_grid.py
    python experiments/run_real_label_pool.py \\
        --csv experiments/run_configs/real_label_naive_fitness.csv \\
        --pool-id <date>-naive-fitness --workers 4
"""
import csv
import json
import os

from build_real_label_grid import HEADER, PROTOCOL_PATH, _entity_dataset, base_row

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, 'run_configs', 'real_label_naive_fitness.csv')

BASELINES = ('best_single', 'greedy_forward')
FITNESSES = ('f1', 'profiled_sigmoid_f1', 'ap', 'range_pr_auc')
SEED = 1


def main():
    protocol = json.load(open(PROTOCOL_PATH))
    detectors = ';'.join(protocol['detectors'])
    threshold_policy = protocol.get('threshold_policy', 'pot_clean')

    rows = []
    for entity in protocol['entities']:
        entity_ds = _entity_dataset(entity, protocol['dataset'])
        for baseline in BASELINES:
            for fitness in FITNESSES:
                row = base_row(f'NAIVEFIT-{entity}-s{SEED}-{baseline}-{fitness}', 'naive_baseline',
                               entity_ds, entity, SEED, detectors, threshold_policy)
                row['baseline_type'] = baseline
                row['fitness'] = fitness
                rows.append(row)

    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT_PATH}: {len(rows)} rows ({len(protocol['entities'])} entities x "
          f"{len(BASELINES)} baselines x {len(FITNESSES)} fitness functions, seed {SEED})")


if __name__ == '__main__':
    main()
