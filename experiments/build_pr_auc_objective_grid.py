"""Real-label grid with exact PR-AUC as training objective: CMA-ES linear
(all seeds) plus best_single and greedy_forward (seed 1).

Usage:
    python experiments/build_pr_auc_objective_grid.py
    python experiments/run_real_label_pool.py \\
        --csv experiments/run_configs/real_label_pr_auc_objective.csv \\
        --pool-id <date>-pr-auc-objective --workers 4
"""
import csv
import json
import os

from build_real_label_grid import HEADER, PROTOCOL_PATH, _entity_dataset, base_row

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_PATH = os.path.join(HERE, 'run_configs', 'real_label_pr_auc_objective.csv')
FITNESS = 'pr_auc'


def main():
    protocol = json.load(open(PROTOCOL_PATH))
    detectors = ';'.join(protocol['detectors'])
    threshold_policy = protocol.get('threshold_policy', 'pot_clean')
    rows = []
    for entity in protocol['entities']:
        ds = _entity_dataset(entity, protocol['dataset'])
        for baseline in ('best_single', 'greedy_forward'):
            row = base_row(f'PRAUC-{entity}-s1-{baseline}', 'naive_baseline', ds, entity, 1, detectors, threshold_policy)
            row.update(baseline_type=baseline, fitness=FITNESS)
            rows.append(row)
        for seed in protocol['seeds']['values']:
            row = base_row(f'PRAUC-{entity}-s{seed}-cmaes', 'dataset', ds, entity, seed, detectors, threshold_policy)
            row.update(config='linear', fitness=FITNESS, maxiter='200', continuous='True')
            rows.append(row)
    with open(OUT_PATH, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    print(f"{OUT_PATH}: {len(rows)} rows")


if __name__ == '__main__':
    main()
