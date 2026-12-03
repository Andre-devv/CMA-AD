"""Baselines of Section 5.1.3: the label-free baselines (uniform, random
k-subset, zero-iteration) and the selection baselines (best single, greedy
selection without replacement). Greedy selection with replacement is
computed in analysis/a71_ges_replacement.py.
"""
import numpy as np
from loguru import logger

from shared.metrics import (
    prauc, get_range_vus_roc, composite_f1_best, composite_f1_at_threshold,
    bias_rank_correlation,
)
from cma_es.combinators import LinearCombinator
from cma_es.config import make_config, _default_k
from cma_es.fitness import (
    _threshold_search_f1_adjusted, _minmax,
    estimate_buffer_length,
)
from cma_es.threshold_calibration import frozen_threshold_report, select_headline_f1

BASELINE_TYPES = (
    "uniform", "best_single", "greedy_forward",
    # Null controls without any learning, run through the same
    # evaluate_weights pipeline as every other baseline.
    "zero_iter_linear", "zero_iter_threshold", "random_k_subset",
)


def uniform_weights(M):
    """w_i = 1/M for every detector -- simplest possible ensemble, zero fitness evals."""
    return np.full(M, 1.0 / M, dtype=np.float64)


def _selection_score_fn(score_fn):
    """None -> point-adjusted train F1; else score_fn(scores, y) from make_fitness."""
    if score_fn is None:
        return lambda scores, y: _threshold_search_f1_adjusted(scores, y)[0]
    return score_fn


def best_single_weights(S_train, y_train, M, score_fn=None):
    """One-hot weight on the detector with the best train score (point-adjusted
    F1 by default, or ``score_fn``). Returns ``(w, best_index)``; M evaluations."""
    score = _selection_score_fn(score_fn)
    best_i, best_f1 = 0, -np.inf
    for i in range(M):
        f1 = score(S_train[:, i], y_train)
        if f1 > best_f1:
            best_f1, best_i = f1, i
    w = np.zeros(M, dtype=np.float64)
    w[best_i] = 1.0
    return w, best_i


def greedy_forward_weights(S_train, y_train, M, max_size=None, score_fn=None):
    """Caruana-style forward ensemble selection, without replacement.

    Starts from the single best detector (``best_single_weights``) so the
    result is never empty, then repeatedly adds whichever remaining detector
    most improves the (equal-weighted mean) ensemble's train F1, stopping as
    soon as no candidate improves it or ``max_size`` detectors are selected
    (default: all M). Returns ``(w, selection_order, n_evals)`` — ``w`` is a
    0/1-support equal-weight vector over the final selection (so it renders
    on the same weight bar chart as one-hot/uniform baselines), and
    ``selection_order`` lists the detector *indices* in the order they were
    added (first entry is the seeding best-single pick).
    """
    max_size = M if max_size is None else max(1, min(int(max_size), M))
    score = _selection_score_fn(score_fn)
    w0, best_i = best_single_weights(S_train, y_train, M, score_fn=score_fn)
    n_evals = M
    selected = [best_i]
    remaining = [i for i in range(M) if i != best_i]
    best_f1_so_far = score(S_train[:, best_i], y_train)

    while remaining and len(selected) < max_size:
        best_candidate, best_candidate_f1 = None, best_f1_so_far
        for i in remaining:
            combo = S_train[:, selected + [i]].mean(axis=1)
            f1 = score(combo, y_train)
            n_evals += 1
            if f1 > best_candidate_f1:
                best_candidate_f1, best_candidate = f1, i
        if best_candidate is None:
            break
        selected.append(best_candidate)
        remaining.remove(best_candidate)
        best_f1_so_far = best_candidate_f1

    w = np.zeros(M, dtype=np.float64)
    w[selected] = 1.0 / len(selected)
    return w, selected, n_evals


def zero_iter_weights(config, M, S_train, k=None, gate_beta=10.0):
    """CMA-ES's own encoding.x0(), decoded with ZERO search iterations --
    null control answering "what do you get from not optimising at all?"
    Returns (combinator, params)."""
    encoding, combinator = make_config(
        config, M, train_scores=S_train, k=k, gate_beta=gate_beta,
        bound_tau=True, tau_bound_percentile=(15.0, 85.0),
    )
    params = encoding.decode(encoding.x0())
    return combinator, params


def random_k_subset_weights(M, k=None, seed=42):
    """Uniform weight over k detectors picked uniformly at random -- null
    control answering "what do you get from a dumb random ensemble, zero
    learning?" k defaults to the same ~M/2 CMA-ES itself uses. The row's
    own seed_base drives which subset gets picked; a grid's own seed sweep
    supplies "several seeds" this way, rather than an internal loop here."""
    k = k or _default_k(M)
    rng = np.random.default_rng(seed)
    idx = rng.choice(M, size=k, replace=False)
    w = np.zeros(M, dtype=np.float64)
    w[idx] = 1.0 / k
    return w


def evaluate_weights(combinator, params, S_train, y_train, S_test, y_test,
                      eval_vus=True, test_series=None, S_clean_train=None, S_clean_train_labels=None,
                      threshold_policy='pot_clean', pot_q=1e-3, pot_init_percentile=98.0):
    """Score a decoded (combinator, params) pair, same protocol as
    ``cmaes_ensemble`` (composite F1 at train threshold, applied to test =
    headline; oracle F1 = upper bound; PR-AUC threshold-free; optional VUS).

    S_clean_train : score matrix on the real, injection-free train data
        (None when train wasn't single-class, so S_train already is clean)
        -- the frozen (combinator, params) is re-scored on it and the
        headline threshold calibrated against that distribution instead of
        y_train, mirroring cmaes_ensemble's threshold_policy. See
        cma_es/threshold_calibration.py.
    S_clean_train_labels : real 0/1 labels for S_clean_train's own rows
        (e.g. the real-label experiment's chron_train, which -- unlike the
        standard anomaly-free train convention -- can itself contain real
        anomalies). Passed through to frozen_threshold_report so the POT/
        3-sigma tail fit only ever sees label==0 points.
    """
    y_scores_train = combinator.combine(S_train, params)
    y_scores_test = combinator.combine(S_test, params)
    test_pr_auc = prauc(y_test, y_scores_test)

    train_f1, train_thresh = _threshold_search_f1_adjusted(y_scores_train, y_train)
    test_f1_oracle, oracle_thresh = _threshold_search_f1_adjusted(y_scores_test, y_test)
    train_f1_composite, train_thresh_composite = composite_f1_best(y_train, y_scores_train)
    test_f1_composite_oracle, _ = composite_f1_best(y_test, y_scores_test)  # upper bound only

    # composite_f1_train policy: train-fit threshold applied to test.
    test_f1_transfer, _, _ = composite_f1_at_threshold(
        y_test, y_scores_test, train_thresh_composite)

    if S_clean_train is not None:
        y_scores_clean_train = combinator.combine(S_clean_train, params)
        clean_train_labels = S_clean_train_labels
    else:
        y_scores_clean_train = y_scores_train
        clean_train_labels = y_train
    threshold_report = frozen_threshold_report(
        y_scores_clean_train, y_test, y_scores_test, q=pot_q, init_percentile=pot_init_percentile,
        clean_train_labels=clean_train_labels)
    best_f1 = select_headline_f1(threshold_policy, test_f1_transfer, threshold_report)

    vus, vus_window = None, None
    if eval_vus and test_series is not None:
        try:
            vus_window = estimate_buffer_length(test_series)
            vus = get_range_vus_roc(_minmax(y_scores_test), y_test, vus_window)
        except Exception as exc:
            logger.warning(f"[baseline] VUS evaluation failed: {exc}")

    # Rank correlation between each detector's AP on the training labels and on
    # the test labels (independent of the baseline weights).
    bias_rho, bias_pval = bias_rank_correlation(S_train, y_train, S_test, y_test)

    return {
        'train_f1': float(train_f1), 'train_threshold': float(train_thresh),
        'train_f1_composite': float(train_f1_composite),
        'train_threshold_composite': float(train_thresh_composite),
        'test_f1_oracle': float(test_f1_oracle), 'oracle_threshold': float(oracle_thresh),
        'test_f1_composite_oracle': float(test_f1_composite_oracle),
        'test_f1_transfer': float(test_f1_transfer),  # composite-F1-on-train, contaminated
        **threshold_report,
        'threshold_policy': threshold_policy,
        'best_f1': float(best_f1),
        'test_pr_auc': float(test_pr_auc),
        'vus': vus, 'vus_window': vus_window,
        'bias_rank_correlation': bias_rho, 'bias_rank_correlation_pval': bias_pval,
    }


def linear_baseline(baseline_type, S_train, y_train, M, max_size=None, seed=42,
                     score_fn=None):
    """Dispatch for every baseline. Returns (combinator, params, n_evals,
    extra) -- extra carries baseline-specific diagnostics.

    score_fn : selection criterion for 'best_single'/'greedy_forward' only.
    """
    if baseline_type == 'uniform':
        w = uniform_weights(M)
        return LinearCombinator(), {'w': w}, 0, {}
    if baseline_type == 'best_single':
        w, best_i = best_single_weights(S_train, y_train, M, score_fn=score_fn)
        return LinearCombinator(), {'w': w}, M, {'selected_index': best_i}
    if baseline_type == 'greedy_forward':
        w, order, n_evals = greedy_forward_weights(S_train, y_train, M, max_size=max_size,
                                                    score_fn=score_fn)
        return LinearCombinator(), {'w': w}, n_evals, {'selection_order': order}
    if baseline_type in ('zero_iter_linear', 'zero_iter_threshold'):
        config = 'linear' if baseline_type == 'zero_iter_linear' else 'threshold'
        combinator, params = zero_iter_weights(config, M, S_train)
        return combinator, params, 0, {}
    if baseline_type == 'random_k_subset':
        w = random_k_subset_weights(M, seed=seed)
        return LinearCombinator(), {'w': w}, 0, {}
    raise ValueError(f"linear_baseline does not handle baseline_type={baseline_type!r}")
