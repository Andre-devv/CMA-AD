"""Real-label ceiling experiment: instead of CMA-ES/GA-Ens/naive
baselines fitting against injected proxy labels, fit against the first half
of an entity's own real, labeled test series and evaluate on the second
half. No injection anywhere -- both halves already carry real (multi-class)
labels, so cma_es.ensemble.cmaes_ensemble's and ga_rf.ensemble_ga.
genetic_algorithm's single-class injection guards see multi-class labels
and skip injection automatically, and naive_baseline's equivalent guard
(experiments/run_experiment.py::run_naive_baseline_result) does the same.

This is the real-label study of the thesis (Section 5.2).

Feasibility and the entity sample come from
experiments/tsb_ad_m_feasibility.py's output,
experiments/tsb_ad_m_real_label_entities.json (entity, source, the
benchmark's own train_end, and this experiment's own cut_index -- all raw,
non-downsampled indices).

Used by experiments/run_experiment.py::load_dataset_and_models when
spec['real_label_split'] is True, so CMA-ES, GA-Ens and the baselines share
the same data and model loading.
"""
import json
import os

ENTITIES_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)),
                             'tsb_ad_m_real_label_entities.json')
# WADI/SWaT chunk-entity metadata, same schema, separate file. Merged into
# the same lookup cache below.
EXTRA_ENTITIES_PATHS = [
    os.path.join(os.path.dirname(os.path.abspath(__file__)),
                 'wadi_swat_real_label_entities.json'),
]

_entities_cache = None


def _entity_meta(entity):
    global _entities_cache
    if _entities_cache is None:
        _entities_cache = {}
        for path in [ENTITIES_PATH] + EXTRA_ENTITIES_PATHS:
            if not os.path.exists(path):
                continue
            with open(path) as f:
                _entities_cache.update({e['entity']: e for e in json.load(f)['entities']})
    meta = _entities_cache.get(entity)
    if meta is None:
        raise ValueError(
            f"{entity!r} is not in {ENTITIES_PATH} or {EXTRA_ENTITIES_PATHS} -- "
            f"it either wasn't sampled or doesn't admit a chronological real-label split. See "
            f"experiments/tsb_ad_m_feasibility.py."
        )
    return meta


def load_chronological_split(dataset, entity, data_dir, downsampling=10):
    """Returns (chron_train_data, chron_test_data): the entity's real
    labeled test portion cut in two at its precomputed cut_index. Both are
    Dataset objects with the SAME (dataset-level) MinMax scaling as a normal
    load_data(group='test') call, so detector scores line up with whatever
    the frozen models were trained against -- only the point of division
    changes here, not the normalization.
    """
    from shared.datasets.load import load_data
    from shared.datasets.dataset import Entity, Dataset

    meta = _entity_meta(entity)
    test_full = load_data(dataset=dataset, group='test', entities=entity,
                          downsampling=downsampling, min_length=256, root_dir=data_dir,
                          normalize=True, verbose=False)
    if not test_full.entities:
        raise RuntimeError(f"could not load dataset={dataset} entity={entity} from {data_dir}")
    e = test_full.entities[0]
    n_ds = e.Y.shape[1]

    # cut_index and train_end are raw indices; downsampling divides the raw axis
    # (see load_tsb_ad_m). The margin of MIN_HALF_RAW absorbs the rounding.
    raw_offset = meta['cut_index'] - meta['train_end']
    cut_ds = int(round(raw_offset / downsampling))
    cut_ds = max(1, min(n_ds - 1, cut_ds))

    chron_train = Entity(Y=e.Y[:, :cut_ds], name=entity, labels=e.labels[:, :cut_ds], verbose=False)
    chron_test = Entity(Y=e.Y[:, cut_ds:], name=entity, labels=e.labels[:, cut_ds:], verbose=False)
    train_data = Dataset(entities=[chron_train], name='tsb-ad-m-chron-train', verbose=False)
    test_data = Dataset(entities=[chron_test], name='tsb-ad-m-chron-test', verbose=False)
    return train_data, test_data
