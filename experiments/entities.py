"""Entity discovery for a dataset on disk (used by run_experiment.discover_entities)."""
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.dirname(HERE)


def known_entities(dataset):
    """Entity names with data on disk for a given dataset, best-effort.

    Anomaly_Archive entities are named from the first 4 underscore-separated
    filename fields (Datasets/load.py::load_anomaly_archive convention) and
    live under the fixed 'Anomaly_Archive' folder regardless of which case
    variant was picked (mirrors load_data's dataset.lower() dispatch). The
    UCR-Med/UCR-Env/UCR-Ind domain subsets (Datasets/load.py::
    ANOMALY_ARCHIVE_SUBSETS) use the same filename convention, just under
    their own folder. Everything else: look for per-entity files directly in
    the dataset folder, or in its 'train' subfolder (SMD/NASA/-style
    layouts), or as subfolders if neither has files.
    """
    if not dataset:
        return []
    try:
        sys.path.insert(0, REPO_ROOT)
        from shared.utils.utils import get_args_from_cmdline
        root = get_args_from_cmdline()['dataset_path']
    except Exception:
        root = os.path.join(REPO_ROOT, 'Data', 'Mononito', 'datasets')

    if dataset.lower() == 'anomaly_archive':
        d = os.path.join(root, 'Anomaly_Archive')
        if not os.path.isdir(d):
            return []
        return sorted({'_'.join(f.split('_')[:4]) for f in os.listdir(d)})

    from shared.datasets.load import ANOMALY_ARCHIVE_SUBSETS
    if dataset.lower() in ANOMALY_ARCHIVE_SUBSETS:
        d = os.path.join(root, ANOMALY_ARCHIVE_SUBSETS[dataset.lower()])
        if not os.path.isdir(d):
            return []
        return sorted({'_'.join(f.split('_')[:4]) for f in os.listdir(d)})

    if dataset.lower() == 'skab':
        from shared.datasets.load import _skab_entities
        return _skab_entities(root)

    base = os.path.join(root, dataset)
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
