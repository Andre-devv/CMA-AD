"""Trains the detector pool for the held-out injection design (see
experiments/proxy_holdout_split.py): every bias-study entity whose clean
train series admits the split gets the same ten architectures as the main
pool, fitted on the first FIT_FRACTION of the series only, saved under
<trained_model_path>/_proxy_holdout.

Usage:
    python experiments/train_proxy_holdout.py --workers 4
"""
import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)
sys.path.insert(0, REPO_ROOT)

from loguru import logger

from train_detectors import base_config, train_single
from experiments.proxy_holdout_split import FIT_FRACTION, admits_split, holdout_models_root

ARCHITECTURES = ['KNN', 'LOF', 'CBLOF', 'RNN', 'RM', 'IForest', 'AutoEncoder', 'HBOS', 'LODA', 'MCD']
PROTOCOL_PATH = os.path.join(HERE, 'bias_study_protocol.json')
OUT_PATH = os.path.join(HERE, 'proxy_holdout_entities.json')


def eligible_entities(cfg):
    """bias_study_protocol.json's entity sets, minus series too short to split."""
    from shared.datasets.load import load_data
    protocol = json.load(open(PROTOCOL_PATH))
    kept, dropped = {}, {}
    for dataset, entities in protocol['entity_sets'].items():
        for entity in entities:
            data = load_data(dataset=dataset, group='train', entities=entity,
                             downsampling=cfg['downsampling'], min_length=cfg['min_length'],
                             root_dir=cfg['dataset_path'], normalize=True, verbose=False)
            n_time = data.entities[0].Y.shape[1]
            (kept if admits_split(n_time) else dropped).setdefault(dataset, []).append(entity)
    return kept, dropped


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--all-variants', action='store_true',
                        help='train every hyperparameter variant (_1, _2, ...), not only '
                             'the ten thesis detectors (_1)')
    args = parser.parse_args()

    cfg = base_config()
    kept, dropped = eligible_entities(cfg)
    json.dump({'fit_fraction': FIT_FRACTION, 'entity_sets': kept, 'too_short': dropped},
              open(OUT_PATH, 'w'), indent=2)
    cfg['training_size'] = FIT_FRACTION
    cfg['trained_model_path'] = holdout_models_root(cfg['trained_model_path'])

    jobs = [(d, e, a) for d, ents in kept.items() for e in ents for a in ARCHITECTURES]
    logger.info(f"{sum(map(len, kept.values()))} entities admit the split "
                f"({sum(map(len, dropped.values()))} too short) -> {len(jobs)} jobs")
    failed = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(train_single, d, e, a, cfg, thesis_pool_only=not args.all_variants):
                   (d, e, a) for d, e, a in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            d, _, a = futures[fut]
            entity, _, success, err = fut.result()
            if not success or err is not None:
                failed.append((d, entity, a, err))
                logger.error(f"[{i}/{len(jobs)}] FAILED {d}/{entity}/{a}: {err}")
            elif i % 50 == 0 or i == len(jobs):
                logger.info(f"[{i}/{len(jobs)}] done")
    logger.info(f"Finished: {len(jobs) - len(failed)} ok, {len(failed)} failed")
    if failed:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
