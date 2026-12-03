"""GA-Ens baseline (RAMSeS paper): genetic algorithm ensemble selection with
a meta-model on top of base detector scores.
"""
import hashlib
import inspect
import os
import pickle
import random
from copy import deepcopy

import numpy as np
from loguru import logger
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.svm import SVC

from shared.metrics import (
    prauc, f1_score, range_based_precision_recall_f1_auc, best_f1_linspace,
    composite_f1_best, composite_f1_at_threshold,
)
from shared.utils.model_selection_utils import evaluate_model

# On-disk cache for evaluate_model()'s output, keyed by (dataset, entity,
# model fingerprint, data content hash). Every top-level pipeline
# (naive_baseline, cma_es, ga_rf) builds its base-detector score matrix once
# per (dataset, entity) before optimising over it, so each detector is
# scored once per (dataset, entity) rather than once per run.
SCORE_CACHE_DIR = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), '.score_cache')


def _model_fingerprint(model):
    """Hash of the model's class source + simple instance attributes, so a
    code fix or hyperparameter change invalidates the cache automatically."""
    try:
        src = inspect.getsource(type(model))
    except (OSError, TypeError):
        src = type(model).__name__
    simple_attrs = {
        k: v for k, v in vars(model).items()
        if isinstance(v, (str, int, float, bool, type(None), tuple))
    }
    payload = repr((src, sorted(simple_attrs.items())))
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def _data_fingerprint(data):
    """Hash of the entity's actual Y + labels content, not just its name --
    so synthetically injected/modified copies of a same-named entity (e.g.
    cma_es's train-proxy-anomaly injection) never collide in the cache.
    Returns None if the content can't be read (caching disabled for that call)."""
    try:
        entity = data.entities[0] if hasattr(data, 'entities') else data
        parts = [np.asarray(entity.Y).tobytes()]
        labels = getattr(entity, 'labels', None)
        if labels is not None:
            parts.append(np.asarray(labels).tobytes())
        return hashlib.sha256(b''.join(parts)).hexdigest()[:16]
    except Exception:
        return None


def _score_cache_path(dataset, data, model_name, model):
    data_fp = _data_fingerprint(data)
    if data_fp is None:
        return None
    model_fp = _model_fingerprint(model)
    # Per-entity name for readable file names; the content hash keeps keys unique.
    data_name = None
    if hasattr(data, 'entities') and data.entities:
        data_name = getattr(data.entities[0], 'name', None)
    if data_name is None:
        data_name = getattr(data, 'name', 'unknown')
    def _safe(s):
        return str(s).replace('/', '_').replace(' ', '_')
    fname = f"{_safe(dataset)}__{_safe(data_name)}__{_safe(model_name)}__{data_fp}__{model_fp}__nocap.pkl"
    return os.path.join(SCORE_CACHE_DIR, fname)

def initialize_population(algorithm_list, population_size, rng=None):
    """Initialize a population of unique ensembles (each size >= 2).

    rng : random.Random instance, optional; defaults to the `random` module.
    """
    rng = rng if rng is not None else random
    population = []
    unique_ensembles = set()

    while len(population) < population_size:
        ensemble_size = rng.randint(1, len(algorithm_list))
        ensemble = rng.sample(algorithm_list, k=ensemble_size)
        ensemble = tuple(sorted(ensemble))  # canonical ordering, for set dedup

        if ensemble not in unique_ensembles and len(ensemble) > 1:
            unique_ensembles.add(ensemble)
            population.append(list(ensemble))

    logger.info(f"Initialized population with {population_size} unique ensembles")
    return population


def _clean(base_model_predictions):
    base_model_predictions = np.array(base_model_predictions, dtype=np.float32)
    return np.nan_to_num(base_model_predictions, nan=0.0, posinf=1.0, neginf=0.0)


def _nearest_nondegenerate_cut(labels, default_cut, lo, hi):
    """Search [lo, hi] for the cut closest to default_cut such that both
    labels[:cut] and labels[cut:] contain >=1 positive. None if no such cut
    exists in range (the entity's single anomaly segment occupies a smaller
    fraction of the series than [lo, hi] can reach -- genuinely unrescuable,
    not a search-radius problem)."""
    n = len(labels)
    csum = np.concatenate([[0], np.cumsum(labels)])
    total = csum[-1]
    if total == 0:
        return None
    best = None
    for cut in range(lo, hi + 1):
        left = csum[cut]
        if left <= 0 or left >= total:
            continue
        if best is None or abs(cut - default_cut) < abs(best - default_cut):
            best = cut
    return best


def split_train_validation(train_data, val_fraction):
    """Carve a chronological (never shuffled) validation fold off the tail
    of each entity in ``train_data``, sized by ``val_fraction``. Ported from
    RAMSeS (``Metrics.Ensemble_GA.split_train_validation``).

    The default tail cut can leave one side single-class (no anomaly to fit
    or select against). If so, search the [0.05, 0.5] val_fraction band for
    the nearest cut giving both sides >=1 positive; raise
    DegenerateHoldoutError if none exists in that band.
    """
    from shared.datasets.dataset import Dataset, Entity

    val_fraction = min(max(float(val_fraction), 0.05), 0.5)
    train_entities, val_entities = [], []
    for e in train_data.entities:
        n = e.n_time
        cut = int(round(n * (1.0 - val_fraction)))
        cut = min(max(cut, 1), n - 1)

        labels_flat = np.asarray(e.labels).ravel()
        degenerate = labels_flat[:cut].sum() == 0 or labels_flat[cut:].sum() == 0
        if degenerate:
            lo = min(max(int(round(n * 0.5)), 1), n - 1)
            hi = min(max(int(round(n * 0.95)), 1), n - 1)
            if lo > hi:
                lo, hi = hi, lo
            fixed_cut = _nearest_nondegenerate_cut(labels_flat, cut, lo, hi)
            if fixed_cut is None:
                raise DegenerateHoldoutError(
                    f"Entity {e.name!r}: no cut in the val_fraction=[0.05, 0.5] "
                    f"band gives both the training and validation fold at "
                    f"least one anomalous point (default cut={cut} put "
                    f"{'the training' if labels_flat[:cut].sum() == 0 else 'the validation'} "
                    f"fold at zero). This entity's anomaly occupies too "
                    f"small a fraction of the series for any split in this "
                    f"band; it should be excluded from the comparison."
                )
            cut = fixed_cut

        train_entities.append(Entity(
            Y=e.Y[..., :cut], X=(e.X[..., :cut] if e.X is not None else None),
            name=e.name, labels=e.labels[..., :cut], mask=e.mask[..., :cut],
        ))
        val_entities.append(Entity(
            Y=e.Y[..., cut:], X=(e.X[..., cut:] if e.X is not None else None),
            name=e.name, labels=e.labels[..., cut:], mask=e.mask[..., cut:],
        ))
    return (Dataset(entities=train_entities, name=train_data.name),
            Dataset(entities=val_entities, name=train_data.name))


def train_meta_model(base_model_predictions, y_true, random_state=None):
    """Train a logistic regression meta-model."""
    meta_model = LogisticRegression(random_state=random_state)
    meta_model.fit(_clean(base_model_predictions), y_true)
    logger.info(f"Trained Logistic Regression meta-model")
    return meta_model


def train_meta_model_rf(base_model_predictions, y_true, random_state=None):
    """Train a random forest meta-model."""
    meta_model = RandomForestClassifier(random_state=random_state)
    meta_model.fit(_clean(base_model_predictions), y_true)
    logger.info(f"Trained Random Forest meta-model")
    return meta_model


def train_meta_model_gbm(base_model_predictions, y_true, random_state=None):
    """Train a gradient boosting machine meta-model."""
    meta_model = GradientBoostingClassifier(random_state=random_state)
    meta_model.fit(_clean(base_model_predictions), y_true)
    logger.info(f"Trained Gradient Boosting Machine meta-model")
    return meta_model


def train_meta_model_svm(base_model_predictions, y_true, random_state=None):
    """Train a support vector machine (SVM) meta-model."""
    meta_model = SVC(probability=True, random_state=random_state)
    meta_model.fit(base_model_predictions, y_true)
    logger.info(f"Trained SVM meta-model")
    return meta_model


def _cached_evaluate_model(data, model, model_name, dataset, use_cache):
    """evaluate_model(), transparently cached on disk (see SCORE_CACHE_DIR /
    _score_cache_path). Falls back to a plain call if dataset is None,
    use_cache is False, or the data/model can't be fingerprinted."""
    cache_path = _score_cache_path(dataset, data, model_name, model) if use_cache and dataset else None
    data_name = None
    if hasattr(data, 'entities') and data.entities:
        data_name = getattr(data.entities[0], 'name', None)
    if data_name is None:
        data_name = getattr(data, 'name', 'unknown')
    if cache_path and os.path.exists(cache_path):
        try:
            with open(cache_path, 'rb') as fh:
                evaluation = pickle.load(fh)
            logger.info(f"[score cache] hit: {model_name} ({dataset}/{data_name})")
            return evaluation
        except Exception:
            logger.warning(f"[score cache] unreadable cache file, recomputing: {cache_path}")

    evaluation = evaluate_model(data, model, model_name)
    if cache_path is not None:
        try:
            os.makedirs(SCORE_CACHE_DIR, exist_ok=True)
            with open(cache_path, 'wb') as fh:
                pickle.dump(evaluation, fh)
            logger.info(f"[score cache] stored: {model_name} ({dataset}/{data_name})")
        except Exception:
            logger.warning(f"[score cache] failed to write cache: {cache_path}")
    return evaluation


def evaluate_model_consistently(data, model, model_name, is_ensemble=False, dataset=None, use_cache=True):
    """Evaluate a model or ensemble of models on data, returning
    (y_true, predictions[, per-model dicts if is_ensemble]).

    dataset: pass the dataset name string to enable the on-disk score cache
    (see _cached_evaluate_model). Skipped if None or use_cache is False.
    """
    if hasattr(data, 'entities') and len(data.entities) > 0:
        raw_labels = data.entities[0].labels
        logger.info(f"RAW LABELS in data before evaluation: shape={raw_labels.shape}, unique={np.unique(raw_labels)}, sum={np.sum(raw_labels)}")

    y_true_agg_dict = {}
    base_model_predictions_dict = {}
    if is_ensemble:
        y_true_agg = None
        base_model_predictions = []

        for sub_model_name in model_name:
            sub_model = model.get(sub_model_name)
            if sub_model:
                try:
                    evaluation = _cached_evaluate_model(data, sub_model, sub_model_name, dataset, use_cache)
                    y_true = evaluation['anomaly_labels'].flatten()
                    y_scores = evaluation['entity_scores'].flatten()

                    if len(y_true) != len(y_scores):
                        logger.error(f"Shape mismatch for {sub_model_name}: y_true={len(y_true)}, y_scores={len(y_scores)}")
                        logger.error(f"  Data shape: {data.entities[0].Y.shape}, labels: {data.entities[0].labels.shape}")
                        continue

                    base_model_predictions.append(y_scores)
                    base_model_predictions_dict[sub_model_name] = y_scores
                    if y_true_agg is None:
                        y_true_agg = y_true
                        y_true_agg_dict[sub_model_name] = y_true
                except Exception as e:
                    logger.error(f"Inference failed for {sub_model_name}: {e}")
                    continue

        if len(base_model_predictions) == 0:
            logger.error("No successful model evaluations in ensemble")
            return None, None, {}, {}

        base_model_predictions = np.array(base_model_predictions).T
        return y_true_agg, base_model_predictions, y_true_agg_dict, base_model_predictions_dict
    else:
        evaluation = _cached_evaluate_model(data, model, model_name, dataset, use_cache)
        y_true = evaluation['anomaly_labels'].flatten()
        y_scores = evaluation['entity_scores'].flatten()

        return y_true, y_scores, y_true_agg_dict, base_model_predictions_dict


def evaluate_individual_models(algorithm_list, test_data, trained_models, compute_range_metrics=True,
                               dataset=None, use_cache=True):
    """Evaluate individual models on test_data.

    compute_range_metrics: whether to also compute the per-detector
    range-based F1/PR-AUC (expensive); pass False when only the raw
    (y_true, y_scores) predictions are needed.

    dataset: pass the dataset name string to enable the on-disk score cache
    (see evaluate_model_consistently). Skipped if None or use_cache is False.
    """
    predictions = {}
    adjusted_y_pred_list = []
    F1_Score_list = []
    PR_AUC_Score_list = []
    for model_name in algorithm_list:
        model = trained_models.get(model_name)
        if model:
            y_true, y_scores, y_true_agg_dict, y_scores_dict = evaluate_model_consistently(
                test_data, model, model_name, dataset=dataset, use_cache=use_cache)

            logger.info(f"y_true shape: {np.array(y_true).shape}, unique values: {np.unique(y_true)}, sum: {np.sum(y_true)}")
            logger.info(f"y_scores shape: {np.array(y_scores).shape}, min: {np.min(y_scores)}, max: {np.max(y_scores)}, mean: {np.mean(y_scores)}")

            predictions[model_name] = (y_true, y_scores)

            if compute_range_metrics:
                # Range-based F1: point-wise F1 is 0 on short synthetic spikes for most detectors.
                from shared.metrics import range_based_precision_recall_f1_auc
                _, _, best_f1, pr_auc, y_pred_binary = range_based_precision_recall_f1_auc(
                    np.asarray(y_true).flatten(), np.asarray(y_scores).flatten()
                )

                logger.info(f"Model {model_name}: F1 score = {best_f1}, PR AUC = {pr_auc}")
                adjusted_y_pred_list.append(y_pred_binary)
                F1_Score_list.append(best_f1)
                PR_AUC_Score_list.append(pr_auc)
            logger.info(f"First 10 scores for model {model_name}: {y_scores[:10]}")
            logger.info(f"First 10 true labels for model {model_name}: {y_true[:10]}")
    return predictions, adjusted_y_pred_list, F1_Score_list, PR_AUC_Score_list


class DegenerateHoldoutError(ValueError):
    """Raised by fitness_function(train_only=False) when the held-out test
    labels are single-class -- synthesizing them would make the reported
    metric meaningless."""


def fitness_function(ensemble, train_data, test_data, trained_models,
                     base_model_predictions_train, algorithm_list,
                     base_model_predictions_test, y_true_train, y_true_test,
                     meta_model_type='svm', f1_metric='composite',
                     fitness_metric='f1', fitness_kwargs=None,
                     train_only=False, pretrained_meta_model=None, extra_out=None,
                     seed=None):
    """Fit a meta-model on the ensemble's base-model columns and score it.

    Parameters
    ----------
    train_only : bool -- False (default): score on the real held-out test
        split (raises DegenerateHoldoutError if single-class). True:
        search-time mode, score on the same train data the meta-model was
        just fit on (mirrors CMA-ES's own fitness loop).
    f1_metric : {'composite', 'adjusted', 'point', 'range'} -- how the
        *reported* best_f1/pr_auc are computed. 'composite' (default)
        matches the RAMSeS paper's protocol.
    fitness_metric : str -- the GA *selection* objective. 'f1' (default) or
        one of CMA-ES's Layer-3 objectives ('sigmoid_f1',
        'profiled_sigmoid_f1', 'ap', 'range_pr_auc', 'vus_pr').
    fitness_kwargs : dict, optional -- extra kwargs forwarded to make_fitness.
    pretrained_meta_model : optional already-fitted meta-model; skips
        refitting and scores with it directly.
    extra_out : dict, optional -- if given, extra_out['meta_model'] is set
        to whichever meta-model object was actually used.
    seed : int, optional -- random_state forwarded to the meta-model
        constructor (RF/GBM/SVM/LR all have non-deterministic fitting by
        default). None keeps the old unseeded sklearn default.

    Returns
    -------
    (best_f1, pr_auc, fitness, y_scores, eval_labels)
    """
    logger.info(f"Evaluating fitness for ensemble: {ensemble}")

    ensemble = sorted(ensemble)  # canonical ordering

    header_array_train = np.array(algorithm_list)
    desired_mask_train = np.isin(header_array_train, ensemble)
    base_model_predictions_train = base_model_predictions_train[:, desired_mask_train]

    if pretrained_meta_model is None and len(np.unique(y_true_train)) < 2:
        # A single-class training fold leaves predict_proba with one column; fail with
        # a clear error instead of an index error.
        raise DegenerateHoldoutError(
            f"Ensemble {ensemble}: training fold has only one class "
            f"({np.unique(y_true_train)}); cannot fit a meta-model with no "
            f"anomaly examples to learn from. This entity should be "
            f"excluded from the comparison."
        )

    if pretrained_meta_model is not None:
        meta_model = pretrained_meta_model
    elif meta_model_type == 'lr':
        meta_model = train_meta_model(base_model_predictions_train, y_true_train, random_state=seed)
    elif meta_model_type == 'rf':
        meta_model = train_meta_model_rf(base_model_predictions_train, y_true_train, random_state=seed)
    elif meta_model_type == 'gbm':
        meta_model = train_meta_model_gbm(base_model_predictions_train, y_true_train, random_state=seed)
    elif meta_model_type == 'svm':
        meta_model = train_meta_model_svm(base_model_predictions_train, y_true_train, random_state=seed)
    else:
        raise ValueError(f"Unknown meta_model_type: {meta_model_type}")

    if extra_out is not None:
        extra_out['meta_model'] = meta_model

    if train_only:
        eval_predictions = base_model_predictions_train
        eval_labels = y_true_train
    else:
        header_array_test = np.array(algorithm_list)
        desired_mask_test = np.isin(header_array_test, ensemble)
        base_model_predictions_test = base_model_predictions_test[:, desired_mask_test]

        if len(np.unique(y_true_test)) < 2:
            raise DegenerateHoldoutError(
                f"Ensemble {ensemble}: held-out test split has only one "
                f"class ({np.unique(y_true_test)}); refusing to synthesize "
                f"the evaluation labels. This entity should be excluded "
                f"from the comparison."
            )

        eval_predictions = base_model_predictions_test
        eval_labels = y_true_test

    eval_predictions = _clean(eval_predictions)
    y_scores = meta_model.predict_proba(eval_predictions)[:, 1]

    if f1_metric == 'composite':
        # F1 protocol of the RAMSeS paper; PR-AUC point-adjusted as in the paper.
        best_f1, _ = composite_f1_best(
            np.asarray(eval_labels).flatten(), np.asarray(y_scores).flatten())
        pr_auc = prauc(eval_labels, y_scores)
    elif f1_metric == 'adjusted':
        best_f1, _, _, _, _, _ = best_f1_linspace(
            np.asarray(y_scores).flatten(), np.asarray(eval_labels).flatten(),
            n_splits=1000, segment_adjust=True, f1_type='standard')
        pr_auc = prauc(eval_labels, y_scores)
    elif f1_metric == 'range':
        _, _, best_f1, pr_auc, _ = range_based_precision_recall_f1_auc(eval_labels, y_scores)
    elif f1_metric == 'point':
        thresholds = np.linspace(0.1, 0.9, 50)
        best_threshold = 0.5
        best_temp_f1 = 0
        for threshold in thresholds:
            y_pred_binary = (y_scores >= threshold).astype(int)
            temp_f1, _, _, _, _, _, _ = f1_score(y_pred_binary, eval_labels)
            if temp_f1 > best_temp_f1:
                best_temp_f1 = temp_f1
                best_threshold = threshold

        y_pred_binary = (y_scores >= best_threshold).astype(int)
        best_f1, precision, recall, TP, TN, FP, FN = f1_score(y_pred_binary, eval_labels)
        pr_auc = prauc(eval_labels, y_scores)
    else:
        raise ValueError(
            f"Unknown f1_metric: {f1_metric!r} (expected 'adjusted', 'point', or 'range')")

    if fitness_metric == 'f1':
        fitness = best_f1
    else:
        # Local import: cma_es/__init__ imports cma_es.ensemble, which imports this module.
        from cma_es.fitness import make_fitness
        fitness_fn = make_fitness(fitness_metric, **(fitness_kwargs or {}))
        fitness = fitness_fn(y_scores, eval_labels)
    logger.info(
        f"Evaluated fitness for ensemble {ensemble} with F1 score {best_f1} and PR AUC {pr_auc}, resulting in fitness {fitness}")
    return best_f1, pr_auc, fitness, y_scores, eval_labels


def selection(population, fitness_scores, num_selected):
    """Select the top num_selected ensembles by fitness score."""
    selected_indices = np.argsort(fitness_scores)[-num_selected:]
    selected = [population[i] for i in selected_indices]
    logger.info(f"Selected top {num_selected} ensembles with scores {fitness_scores}")
    return selected


def crossover(parent1, parent2, rng=None):
    """Uniform crossover over detector membership (each detector in exactly
    one parent has a 50/50 chance of joining the child; detectors in both
    parents always do -- a plain set union would only ever grow ensembles).

    rng : random.Random instance, optional; defaults to the `random` module.
    """
    rng = rng if rng is not None else random
    both = set(parent1) & set(parent2)
    either_only = (set(parent1) | set(parent2)) - both
    # Iterate in sorted order: set order depends on per-process string hashing,
    # which would make the draws differ between runs with the same seed.
    child = set(both) | {m for m in sorted(either_only) if rng.random() < 0.5}

    if len(child) < 2:  # fall back to the union rather than risk an empty/singleton ensemble
        child = set(parent1) | set(parent2)

    child = sorted(child)
    logger.info(f"Crossover parents {parent1} and {parent2} to create child {child}")
    return child


def mutate(ensemble, mutation_rate, algorithm_list, rng=None):
    """Mutate an ensemble: per-position swap and possible add/remove, each
    gated by mutation_rate.

    rng : random.Random instance, optional; defaults to the `random` module.
    """
    rng = rng if rng is not None else random
    mutated_ensemble = ensemble.copy()
    for i in range(len(mutated_ensemble)):
        if rng.random() < mutation_rate:
            available_models = [model for model in algorithm_list if model not in mutated_ensemble]
            if available_models:
                original_model = mutated_ensemble[i]
                mutated_ensemble[i] = rng.choice(available_models)
                logger.info(f"Mutated model {original_model} to {mutated_ensemble[i]} in ensemble {ensemble}")
            else:
                logger.warning(f"No available models to mutate in the ensemble: {mutated_ensemble}")

    if rng.random() < mutation_rate:
        if len(mutated_ensemble) > 3 and rng.random() > 0.5:
            model_to_remove = rng.choice(mutated_ensemble)
            mutated_ensemble.remove(model_to_remove)
            logger.info(f"Removed model {model_to_remove} from ensemble {ensemble}")
        else:
            possible_models = [model for model in algorithm_list if model not in mutated_ensemble]
            if possible_models:
                model_to_add = rng.choice(possible_models)
                mutated_ensemble.append(model_to_add)
                logger.info(f"Added model {model_to_add} to ensemble {ensemble}")
            else:
                logger.warning(f"No available models to add to the ensemble: {mutated_ensemble}")

    return sorted(mutated_ensemble)  # canonical ordering


def genetic_algorithm(dataset, entity, train_data, test_data, algorithm_list, trained_models, meta_model_type,
                      population_size, generations, mutation_rate, f1_metric='composite',
                      fitness_metric='f1', fitness_kwargs=None, on_generation=None,
                      extra_out=None, seed=42, train_inject_rate_multiplier=1.0,
                      train_inject_mode='spike', val_fraction=0.2, telemetry=None,
                      threshold_policy='pot_clean', pot_q=1e-3, pot_init_percentile=98.0):
    """Run the genetic algorithm to find the best ensemble of models.

    test_data is touched exactly once, for the final report after selection
    is decided.

    Parameters
    ----------
    train_data : Dataset -- meta-model is fit on it every generation.
    test_data : Dataset -- the real held-out set, scored once after selection.
    val_fraction : float or None -- default 0.2: train_data is split via
        split_train_validation before anything else touches it, and GA
        fitness is scored on that held-out val fold rather than on the same
        rows the meta-model was fit on. Without this, an unregularized
        RF/GBM meta-model can fit train near-perfectly regardless of which
        detectors are in the ensemble, so every candidate scores identically
        and the GA has no selection signal. Falls back to scoring on train
        (with a warning) if the val fold is single-class. None scores on
        the training rows.
    f1_metric : {'composite', 'adjusted', 'point', 'range'} -- see fitness_function.
    fitness_metric, fitness_kwargs : GA selection objective -- see fitness_function.
    on_generation : callable, optional -- on_generation(gen_1_based, generations,
        best_fitness_so_far), called after each generation (progress signal
        for long runs).
    extra_out : dict, optional -- populated with {'train_f1', 'train_pr_auc',
        'train_fitness', 'y_scores_test', 'fitted_meta_model'} -- these hold
        whatever the generation loop actually scored against (val when
        val_fraction was used, train otherwise), duplicated under
        'val_f1'/'val_pr_auc'/'val_fitness' plus a 'used_val_fitness' bool
        when it was.
    seed : int -- RNG seed for the whole run: train-injection, population
        init/crossover/mutation (a local random.Random(seed), not the global
        `random` module), and every meta-model's random_state. Default 42,
        matching cmaes_ensemble's default. Same seed + same input data =
        bit-reproducible.
    train_inject_rate_multiplier : float -- injection rate multiplier
        (single-class train only). Default 1.0.
    train_inject_mode : str -- injection mode passed to
        inject_train_proxy_anomalies. Default 'spike'.
    telemetry : ga_rf.telemetry.GATelemetryRecorder, optional -- if given,
        record_generation(gen, fitness_scores, population) is called once
        per generation and finalize() once at the end, for per-generation
        analysis after the run (mirrors cma_es's TelemetryRecorder).
    threshold_policy, pot_q, pot_init_percentile : same meaning as
        cmaes_ensemble's -- which threshold becomes the headline best_f1
        (default 'pot_clean': calibrated on the frozen final_meta_model's
        score distribution on the real, injection-free train data, not on
        the injected proxy labels). See cma_es/threshold_calibration.py.

    Returns
    -------
    (best_ensemble, best_f1, best_pr_auc, best_fitness,
     individual_predictions_test, base_model_predictions_train,
     base_model_predictions_test, y_true_train, y_true_test, meta_model_type)
    -- the final one-shot evaluation on test_data, not the train-side
    selection values.

    Raises
    ------
    DegenerateHoldoutError : if the real test_data split for best_ensemble
        is single-class. Callers running a batch should catch this per
        entity and exclude it (mirrors run_all_entities's handling).
    """
    # Local RNG, so a fixed seed makes the GA reproducible without touching the
    # global random state.
    rng = random.Random(seed)

    logger.info(f"  → Initializing GA population (size={population_size})...")
    import time as time_module
    start_init = time_module.time()
    population = initialize_population(algorithm_list, population_size, rng=rng)
    logger.info(f"  ✓ Population initialized in {time_module.time() - start_init:.2f}s")
    evaluated_ensembles = {}  # cache of ensemble -> fitness_function result

    best_f1 = 0
    best_pr_auc = 0
    best_fitness = -1  # below any real fitness score (F1's floor is 0.0); see notes
    best_ensemble = None

    # Training-split injection as in CMA-ES (only if the split is single-class).
    # Local import, see fitness_function.
    train_labels_check = np.asarray(train_data.entities[0].labels).ravel()
    # Clean training data before injection, used by threshold_policy
    # 'pot_clean' and '3sigma_clean'.
    clean_train_data = deepcopy(train_data)
    if len(np.unique(train_labels_check)) < 2:
        from cma_es.train_injection import inject_train_proxy_anomalies
        test_labels_anchor = np.asarray(test_data.entities[0].labels).ravel()
        anomaly_rate_test = float(np.mean(test_labels_anchor > 0))
        logger.warning(
            f"[GA-Ens] Single class in train labels — injecting synthetic "
            f"train-proxy anomalies (test anchor rate={anomaly_rate_test:.4f})."
        )
        train_data, inject_info = inject_train_proxy_anomalies(
            train_data, anomaly_rate_test,
            rate_multiplier=train_inject_rate_multiplier, seed=seed,
            mode=train_inject_mode,
        )
        logger.info(f"[GA-Ens] Train-proxy injection: {inject_info}")

    # Cut the validation fold after the injection, so injected anomalies are
    # spread over the whole training series before the tail is split off.
    val_data = None
    if val_fraction is not None:
        train_data, val_data = split_train_validation(train_data, val_fraction)
        val_labels_check = np.asarray(val_data.entities[0].labels).ravel()
        if len(np.unique(val_labels_check)) < 2:
            logger.warning(
                f"[GA-Ens] val_fraction={val_fraction} produced a single-class "
                f"validation fold ({np.unique(val_labels_check)}); falling back "
                f"to scoring fitness on train (val_fraction=None behavior) for "
                f"this run."
            )
            val_data = None

    logger.info(f"  → Evaluating all {len(algorithm_list)} models on train (for meta-model + selection)...")
    start_train = time_module.time()
    y_true_train, base_model_predictions_train, y_true_train_dict, base_model_predictions_train_dict = evaluate_model_consistently(
        train_data,
        trained_models,
        algorithm_list,
        is_ensemble=True, dataset=dataset)
    logger.info(f"  ✓ Train evaluation complete in {time_module.time() - start_train:.2f}s")

    if base_model_predictions_train.ndim != 2 or base_model_predictions_train.shape[1] != len(algorithm_list):
        # A detector that fails during scoring would shift the score columns.
        evaluated = set(base_model_predictions_train_dict.keys())
        missing = [name for name in algorithm_list if name not in evaluated]
        raise RuntimeError(
            f"[GA-Ens] Train score matrix has shape {base_model_predictions_train.shape}, "
            f"expected (N, {len(algorithm_list)}) for algorithm_list={algorithm_list}. "
            f"Detectors {missing} produced no train predictions (evaluate_model_consistently "
            f"silently skips failed detectors, which would misalign every subsequent column). "
            f"Remove them from algorithm_list or fix their evaluation."
        )

    base_model_predictions_val, y_true_val = None, None
    if val_data is not None:
        logger.info(f"  → Evaluating all {len(algorithm_list)} models on the held-out validation fold...")
        start_val = time_module.time()
        y_true_val, base_model_predictions_val, _, base_model_predictions_val_dict = evaluate_model_consistently(
            val_data, trained_models, algorithm_list, is_ensemble=True, dataset=dataset)
        logger.info(f"  ✓ Validation evaluation complete in {time_module.time() - start_val:.2f}s")

        if base_model_predictions_val.ndim != 2 or base_model_predictions_val.shape[1] != len(algorithm_list):
            evaluated = set(base_model_predictions_val_dict.keys())
            missing = [name for name in algorithm_list if name not in evaluated]
            raise RuntimeError(
                f"[GA-Ens] Validation score matrix has shape {base_model_predictions_val.shape}, "
                f"expected (N, {len(algorithm_list)}) for algorithm_list={algorithm_list}. "
                f"Detectors {missing} produced no validation predictions. "
                f"Remove them from algorithm_list or fix their evaluation."
            )

    logger.info(
        f"  ✓ Meta-model preparation complete. Starting GA generations "
        f"(selecting on {'held-out val' if val_data is not None else 'train'})...")
    for generation in range(generations):
        logger.info(f"Generation {generation + 1}")

        fitness_results = []
        for ensemble in population:
            if ensemble is not None:
                ensemble_key = tuple(sorted(ensemble))
                if ensemble_key not in evaluated_ensembles:
                    if val_data is not None:
                        # Fit on train, score on the validation fold.
                        fitness_result = fitness_function(ensemble, train_data, val_data, trained_models,
                                                          base_model_predictions_train, algorithm_list,
                                                          base_model_predictions_val, y_true_train, y_true_val,
                                                          meta_model_type=meta_model_type, f1_metric=f1_metric,
                                                          fitness_metric=fitness_metric, fitness_kwargs=fitness_kwargs,
                                                          train_only=False, seed=seed)
                    else:
                        fitness_result = fitness_function(ensemble, train_data, train_data, trained_models,
                                                          base_model_predictions_train, algorithm_list,
                                                          base_model_predictions_train, y_true_train, y_true_train,
                                                          meta_model_type=meta_model_type, f1_metric=f1_metric,
                                                          fitness_metric=fitness_metric, fitness_kwargs=fitness_kwargs,
                                                          train_only=True, seed=seed)
                    evaluated_ensembles[ensemble_key] = fitness_result

                else:
                    fitness_result = evaluated_ensembles[ensemble_key]
                fitness_results.append(fitness_result)

        fitness_scores = [result[2] for result in fitness_results]
        f1_scores = [result[0] for result in fitness_results]
        pr_aucs = [result[1] for result in fitness_results]

        if telemetry is not None:
            telemetry.record_generation(generation + 1, fitness_scores, population)

        selected = selection(population, fitness_scores, max(1, population_size // 2))
        new_population = selected.copy()

        while len(new_population) < population_size:
            if len(selected) > 1:
                parent1, parent2 = rng.sample(selected, 2)
                child = crossover(parent1, parent2, rng=rng)
            else:
                child = selected[0]
            # Algorithm 1, steps 11-13: mutation gated by one Bernoulli draw per child.
            if rng.random() < mutation_rate:
                child = mutate(child, mutation_rate, algorithm_list, rng=rng)
            new_population.append(child)

        # Scores are aligned with `population`, not `new_population`.
        best_idx = np.argmax(fitness_scores)
        if fitness_scores[best_idx] > best_fitness:
            best_f1 = f1_scores[best_idx]
            best_pr_auc = pr_aucs[best_idx]
            best_fitness = fitness_scores[best_idx]
            best_ensemble = population[best_idx]

        population = new_population

        logger.info(f"End of Generation {generation + 1}, Population: {population}")
        if on_generation is not None:
            on_generation(generation + 1, generations, best_fitness)

    if telemetry is not None:
        telemetry.finalize()

    if best_ensemble is None:  # only a pathological generations=0/empty-population call
        best_ensemble = population[0]

    train_f1, train_pr_auc, train_fitness = best_f1, best_pr_auc, best_fitness
    _search_split = 'val' if val_data is not None else 'train'
    logger.info(
        f"Best ensemble on {_search_split} (search-time score): {best_ensemble} with F1 {train_f1}, "
        f"PR AUC {train_pr_auc}, fitness {train_fitness}")
    if extra_out is not None:
        # 'train_*' hold the scores the search used (validation fold if used, else
        # train); 'val_*' and 'used_val_fitness' below say which.
        extra_out.update(train_f1=train_f1, train_pr_auc=train_pr_auc,
                         train_fitness=train_fitness, used_val_fitness=(val_data is not None))
        if val_data is not None:
            extra_out.update(val_f1=train_f1, val_pr_auc=train_pr_auc, val_fitness=train_fitness)

    # Final evaluation on the held-out test split; a single-class test split
    # raises DegenerateHoldoutError.
    logger.info(f"  → Evaluating all {len(algorithm_list)} models on the REAL held-out test split "
               f"(one-shot, final report only)...")
    individual_predictions_test, _, _, _ = evaluate_individual_models(
        algorithm_list, test_data, trained_models, compute_range_metrics=False, dataset=dataset)

    # A detector that fails during scoring would shift the score columns.
    missing_test = [name for name in algorithm_list if name not in individual_predictions_test]
    if missing_test:
        raise RuntimeError(
            f"[GA-Ens] Detectors {missing_test} produced no test predictions; the "
            f"score matrix would misalign with algorithm_list. Remove them from "
            f"algorithm_list or fix their evaluation."
        )

    y_true_test_real, test_cols = None, []
    for model_name in algorithm_list:
        yt, ys = individual_predictions_test[model_name]
        test_cols.append(ys)
        if y_true_test_real is None:
            y_true_test_real = yt
    base_model_predictions_test_real = np.array(test_cols).T

    _final_fit_out = {}
    test_f1_oracle, best_pr_auc, best_fitness, y_scores_test_real, y_true_test_real = fitness_function(
        best_ensemble, train_data, test_data, trained_models,
        base_model_predictions_train, algorithm_list,
        base_model_predictions_test_real, y_true_train, y_true_test_real,
        meta_model_type=meta_model_type, f1_metric=f1_metric,
        fitness_metric=fitness_metric, fitness_kwargs=fitness_kwargs,
        extra_out=_final_fit_out, seed=seed,
    )
    final_meta_model = _final_fit_out.get('meta_model')

    # composite_f1_train: threshold from the meta-model scores on train, applied
    # to test. test_f1_oracle is an upper-bound reference only.
    train_ensemble_mask = np.isin(np.array(algorithm_list), best_ensemble)
    y_scores_train_final = final_meta_model.predict_proba(
        _clean(base_model_predictions_train[:, train_ensemble_mask]))[:, 1]
    train_f1_composite, train_thresh_composite = composite_f1_best(
        y_true_train, y_scores_train_final)
    test_f1_transfer, _, _ = composite_f1_at_threshold(
        y_true_test_real, y_scores_test_real, train_thresh_composite)

    # Calibrate on the clean training data (before injection). Local import, see
    # above.
    from cma_es.threshold_calibration import frozen_threshold_report, select_headline_f1
    _, base_model_predictions_clean_train, _, _ = evaluate_model_consistently(
        clean_train_data, trained_models, algorithm_list, is_ensemble=True, dataset=dataset)
    y_scores_clean_train_final = final_meta_model.predict_proba(
        _clean(base_model_predictions_clean_train[:, train_ensemble_mask]))[:, 1]
    threshold_report = frozen_threshold_report(
        y_scores_clean_train_final, y_true_test_real, y_scores_test_real,
        q=pot_q, init_percentile=pot_init_percentile, clean_train_labels=train_labels_check)
    best_f1 = select_headline_f1(threshold_policy, test_f1_transfer, threshold_report)

    if extra_out is not None:
        # Final meta-model fitted on the data the search used, so the ensemble can be
        # applied to other data via fitness_function(..., pretrained_meta_model=...).
        extra_out['fitted_meta_model'] = final_meta_model
        extra_out['test_f1_oracle'] = float(test_f1_oracle)  # upper bound
        extra_out['test_f1_transfer'] = float(test_f1_transfer)  # composite-F1-on-train, contaminated
        extra_out['train_f1_composite_final'] = float(train_f1_composite)
        extra_out['train_threshold_composite'] = float(train_thresh_composite)
        extra_out.update(threshold_report)
        extra_out['threshold_policy'] = threshold_policy
        extra_out['best_f1'] = float(best_f1)  # headline == the policy above's F1
    logger.info(
        f"Best ensemble found: {best_ensemble} with FINAL held-out test F1 "
        f"({threshold_policy})={best_f1:.4f} | contaminated (composite-F1-on-train)="
        f"{test_f1_transfer:.4f} | oracle upper bound="
        f"{test_f1_oracle:.4f} | PR AUC {best_pr_auc}, fitness {best_fitness}")
    if extra_out is not None:
        extra_out.update(y_scores_test=y_scores_test_real)

    return (best_ensemble, best_f1, best_pr_auc, best_fitness,
            individual_predictions_test, base_model_predictions_train,
            base_model_predictions_test_real, y_true_train, y_true_test_real,
            meta_model_type)
