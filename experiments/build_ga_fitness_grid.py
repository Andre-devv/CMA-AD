"""GA-Ens real-label grid: the ga_rf arm of build_real_label_grid.py with a
different fitness_metric (default 'pr_auc').

Usage:
    python experiments/build_ga_fitness_grid.py [fitness_metric]
    python experiments/run_real_label_pool.py \\
        --csv experiments/run_configs/real_label_ga_<fitness_metric>.csv \\
        --pool-id <date>-ga-<fitness_metric> --workers 4
"""
import csv
import json
import os
import sys

from build_real_label_grid import HEADER, PROTOCOL_PATH, _entity_dataset, base_row

HERE = os.path.dirname(os.path.abspath(__file__))


def main():
    fitness_metric = sys.argv[1] if len(sys.argv) > 1 else 'pr_auc'
    protocol = json.load(open(PROTOCOL_PATH))
    detectors = ';'.join(protocol['detectors'])
    threshold_policy = protocol.get('threshold_policy', 'pot_clean')
    rows = []
    for entity in protocol['entities']:
        entity_ds = _entity_dataset(entity, protocol['dataset'])
        for seed in protocol['seeds']['values']:
            row = base_row(f'GAFIT-{entity}-s{seed}-garf-{fitness_metric}', 'ga_baseline',
                           entity_ds, entity, seed, detectors, threshold_policy)
            row.update(meta_model_type='rf', fitness_metric=fitness_metric, population_size='20',
                       generations='20', mutation_rate='0.1', f1_metric='composite',
                       use_val_threshold='True', val_fraction='0.2')
            rows.append(row)
    out_path = os.path.join(HERE, 'run_configs', f'real_label_ga_{fitness_metric}.csv')
    with open(out_path, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"{out_path}: {len(rows)} rows ({len(protocol['entities'])} entities x "
          f"{len(protocol['seeds']['values'])} seeds, rf, fitness_metric={fitness_metric})")


if __name__ == '__main__':
    main()
