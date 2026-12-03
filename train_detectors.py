#!/usr/bin/env python
"""Train the detector pool for one or more dataset entities, in parallel.

By default this trains the ten detectors of the thesis pool (LOF_1, KNN_1,
CBLOF_1, IFOREST_1, RM_1, RNN_1, AUTOENCODER_1, HBOS_1, LODA_1, MCD_1): the
first configuration of each architecture's hyperparameter grid
(shared/model_training/hyperparameter_grids.py). --all-variants also trains
the other grid entries (_2, _3, ...), which the thesis does not use.

Work is split at (entity, architecture) granularity, so a worker picks up the
next task instead of grinding through one entity's slow architectures (RNN,
AutoEncoder) while other workers sit idle.

Usage:
    # the 54 TSB-AD-M series of the real-label study
    python train_detectors.py --dataset TSB-AD-M --entities-file experiments/tsb_ad_m_real_label_entities.json --workers 8

    # every entity discovered for a dataset
    python train_detectors.py --dataset SWAT --all --workers 8

    # one entity, two architectures
    python train_detectors.py --dataset SKAB --entity other-11 --architectures LODA,MCD --workers 1
"""
import argparse
import os
import sys
from concurrent.futures import ProcessPoolExecutor, as_completed

from loguru import logger

ALGORITHM_LIST = ['KNN', 'LOF', 'CBLOF', 'RNN', 'RM', 'IForest', 'AutoEncoder', 'HBOS', 'LODA', 'MCD']


def list_entities(dataset, dataset_path):
    """Best-effort entity discovery for a dataset directory, mirroring
    experiments/entities.py::known_entities."""
    if dataset.lower() == 'anomaly_archive':
        d = os.path.join(dataset_path, 'Anomaly_Archive')
        return sorted({'_'.join(f.split('_')[:4]) for f in os.listdir(d)})
    from shared.datasets.load import ANOMALY_ARCHIVE_SUBSETS
    if dataset.lower() in ANOMALY_ARCHIVE_SUBSETS:
        d = os.path.join(dataset_path, ANOMALY_ARCHIVE_SUBSETS[dataset.lower()])
        return sorted({'_'.join(f.split('_')[:4]) for f in os.listdir(d)})
    if dataset.lower() == 'skab':
        from shared.datasets.load import _skab_entities
        return _skab_entities(dataset_path)
    base = os.path.join(dataset_path, dataset)
    for d in (os.path.join(base, 'train'), base):
        if not os.path.isdir(d):
            continue
        entries = os.listdir(d)
        files = [f for f in entries if os.path.isfile(os.path.join(d, f))]
        if files:
            return sorted({os.path.splitext(f)[0] for f in files})
        subdirs = [f for f in entries if os.path.isdir(os.path.join(d, f))]
        if subdirs:
            return sorted(subdirs)
    return []


def base_config():
    """Load Configs/config.yml defaults via the shared CLI parser, with a
    clean argv so its own --dataset/--entity/... flags don't collide with
    ours (same trick as run_experiment.py::load_dataset_and_models)."""
    from shared.utils.utils import get_args_from_cmdline
    argv_backup, sys.argv = sys.argv, sys.argv[:1]
    try:
        return get_args_from_cmdline()
    finally:
        sys.argv = argv_backup


def train_one(dataset, entity, cfg, algorithm_list=None, overwrite=None, thesis_pool_only=True):
    """Runs in a worker process: train the detector pool for one entity.

    ``algorithm_list``/``overwrite`` default to this module's ``ALGORITHM_LIST``
    and ``cfg['overwrite']`` (the CLI/config.yml behavior) when not given, so
    callers that only pass ``(dataset, entity, cfg)`` — e.g. this script's own
    ``main()`` — see no change; run_experiment.run_train passes both explicitly.
    """
    import torch
    torch.set_num_threads(1)  # avoid thread oversubscription across workers
    from shared.model_training.train import TrainModels

    try:
        trainer = TrainModels(
            dataset=dataset,
            entity=entity,
            algorithm_list=algorithm_list if algorithm_list is not None else ALGORITHM_LIST,
            downsampling=cfg['downsampling'],
            min_length=cfg['min_length'],
            root_dir=cfg['dataset_path'],
            training_size=cfg['training_size'],
            overwrite=cfg['overwrite'] if overwrite is None else overwrite,
            verbose=False,
            save_dir=cfg['trained_model_path'],
            thesis_pool_only=thesis_pool_only,
        )
        trainer.train_models()
        failed = trainer.failed_architectures
        note = f"architectures failed: {', '.join(failed)}" if failed else None
        return entity, True, note
    except Exception as exc:
        return entity, False, repr(exc)


def train_single(dataset, entity, algorithm, cfg, overwrite=None, thesis_pool_only=True):
    """Runs in a worker process: train exactly one architecture for one
    entity -- the atomic task ``main()``'s work queue submits. Same
    plumbing as ``train_one``, just ``algorithm_list=[algorithm]`` so a
    worker returns (and can pick up the next queued task) as soon as this
    one architecture is done, instead of only after an entity's entire
    algorithm_list finishes.
    """
    import torch
    torch.set_num_threads(1)  # avoid thread oversubscription across workers
    from shared.model_training.train import TrainModels

    try:
        trainer = TrainModels(
            dataset=dataset,
            entity=entity,
            algorithm_list=[algorithm],
            downsampling=cfg['downsampling'],
            min_length=cfg['min_length'],
            root_dir=cfg['dataset_path'],
            training_size=cfg['training_size'],
            overwrite=cfg['overwrite'] if overwrite is None else overwrite,
            verbose=False,
            save_dir=cfg['trained_model_path'],
            thesis_pool_only=thesis_pool_only,
        )
        trainer.train_models()
        failed = trainer.failed_architectures
        return entity, algorithm, True, (algorithm if failed else None)
    except Exception as exc:
        return entity, algorithm, False, repr(exc)


def main():
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--dataset', required=True)
    parser.add_argument('--entity', help='entity id, or comma-separated list of entity ids')
    parser.add_argument('--all', action='store_true',
                        help='train every entity discovered for --dataset')
    parser.add_argument('--entities-file',
                        help='JSON entity list with an "entities" field (e.g. '
                             'experiments/tsb_ad_m_real_label_entities.json); trains the '
                             'listed entities that exist for --dataset')
    parser.add_argument('--workers', type=int, default=max(1, (os.cpu_count() or 4) - 1),
                        help='parallel worker processes (default: cpu_count - 1)')
    parser.add_argument('--architectures',
                        help='comma-separated architecture names to train instead of the '
                             f'module default ({",".join(ALGORITHM_LIST)}), e.g. LODA,MCD')
    parser.add_argument('--overwrite', action='store_true',
                        help='retrain (and replace the saved .pth for) architectures already trained')
    parser.add_argument('--all-variants', action='store_true',
                        help='train every hyperparameter variant of each architecture '
                             '(_1, _2, ...), not only the thesis pool (_1)')
    args = parser.parse_args()

    if sum(map(bool, (args.entity, args.all, args.entities_file))) != 1:
        parser.error('pass exactly one of --entity <id>[,<id>...], --all or --entities-file')

    algorithm_list = ([a.strip() for a in args.architectures.split(',') if a.strip()]
                      if args.architectures else ALGORITHM_LIST)

    cfg = base_config()
    if args.overwrite:
        cfg['overwrite'] = True
    if args.entities_file:
        import json
        with open(args.entities_file) as f:
            listed = [r['entity'] if isinstance(r, dict) else r for r in json.load(f)['entities']]
        available = set(list_entities(args.dataset, cfg['dataset_path']))
        entities = [e for e in listed if e in available]
        logger.info(f"{args.entities_file}: {len(listed)} listed, {len(entities)} found "
                    f"for dataset={args.dataset}")
    elif args.all:
        entities = list_entities(args.dataset, cfg['dataset_path'])
    else:
        entities = [e.strip() for e in args.entity.split(',') if e.strip()]
    if not entities:
        raise SystemExit(f"no entities found for dataset={args.dataset} "
                         f"under {cfg['dataset_path']}")

    jobs = [(e, a) for e in entities for a in algorithm_list]
    logger.info(f"Training {len(entities)} entit{'y' if len(entities) == 1 else 'ies'} "
                f"x {len(algorithm_list)} architectures = {len(jobs)} jobs "
                f"on dataset={args.dataset} with {args.workers} worker(s): {algorithm_list}"
                f"{' (all variants)' if args.all_variants else ' (thesis pool, _1 only)'}")

    ok, failed = [], []
    entity_failed_archs = {}  # entity -> [architectures that failed], for the summary
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(train_single, args.dataset, e, a, cfg,
                               thesis_pool_only=not args.all_variants): (e, a) for e, a in jobs}
        for i, fut in enumerate(as_completed(futures), 1):
            entity, algorithm, success, err = fut.result()
            if success and err is None:
                ok.append((entity, algorithm))
                logger.info(f"[{i}/{len(jobs)}] done: {entity} / {algorithm}")
            elif success:
                ok.append((entity, algorithm))
                entity_failed_archs.setdefault(entity, []).append(algorithm)
                logger.warning(f"[{i}/{len(jobs)}] done (failed): {entity} / {algorithm}")
            else:
                failed.append((entity, algorithm, err))
                logger.error(f"[{i}/{len(jobs)}] FAILED: {entity} / {algorithm} -- {err}")

    logger.info(f"Finished: {len(ok)} succeeded, {len(failed)} failed (of {len(jobs)} jobs, "
                f"{len(entities)} entities)")
    if entity_failed_archs:
        for entity, archs in entity_failed_archs.items():
            logger.warning(f"  {entity}: architectures failed: {', '.join(archs)}")
    if failed:
        for entity, algorithm, err in failed:
            logger.error(f"  {entity} / {algorithm}: {err}")
        raise SystemExit(1)


if __name__ == "__main__":
    main()
