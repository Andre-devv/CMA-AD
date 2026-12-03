"""Injection study on a held-out split: the detectors are fitted on the first
part of an entity's clean train series, and the synthetic anomalies are
injected into the rest, which no detector has seen.

Without this, injection targets the very data the detectors were fitted on,
and detectors that memorise their fit data (KNN, LOF) flag any modified
window trivially -- on the old design KNN was the best detector on the
injected labels in 57% of runs and on the real test labels in 5%.

Detectors for this design live under <trained_model_path>/PROXY_HOLDOUT_SUBDIR
(trained by experiments/train_proxy_holdout.py with the same
training_size=FIT_FRACTION cut TrainModels applies). Wired into
experiments/run_experiment.py via spec['proxy_holdout']=True.
"""
import os

FIT_FRACTION = 0.5
PROXY_HOLDOUT_SUBDIR = '_proxy_holdout'
# Each part must still be a usable series (same floor as config.yml's min_length).
MIN_PART_LENGTH = 256


def holdout_models_root(models_root):
    return os.path.join(models_root, PROXY_HOLDOUT_SUBDIR)


def fit_cut(n_time):
    """Index where the detector-fit part ends -- same expression as
    TrainModels' own training_size cut, so the two can never disagree."""
    return int(FIT_FRACTION * n_time)


def admits_split(n_time):
    cut = fit_cut(n_time)
    return cut >= MIN_PART_LENGTH and n_time - cut >= MIN_PART_LENGTH


def holdout_part(train_data):
    """The part of a clean train Dataset the holdout detectors were NOT
    fitted on (same scaling as the full split; only the range changes)."""
    from shared.datasets.dataset import Entity, Dataset

    e = train_data.entities[0]
    cut = fit_cut(e.Y.shape[1])
    if not admits_split(e.Y.shape[1]):
        raise ValueError(
            f"{e.name!r}: clean train has {e.Y.shape[1]} points, too short for a "
            f"{FIT_FRACTION:.0%} fit / holdout split with {MIN_PART_LENGTH} points each")
    part = Entity(Y=e.Y[:, cut:], name=e.name, labels=e.labels[:, cut:], verbose=False)
    return Dataset(entities=[part], name=f'{train_data.name}-holdout', verbose=False)
