"""Label-free threshold calibration against an ensemble's own score
distribution on real, injection-free train data.

The pipeline's other threshold policy (``composite_f1_best`` on train) is
fit directly against ``y_true_train``, which is injected proxy-anomaly
labels whenever train is single-class -- the decision boundary then reflects
the shape of the synthetic spikes, not the real noise floor. These
functions calibrate against the frozen ensemble's scores on the untouched
train data instead: no labels, no test-set access.
"""
import numpy as np
from scipy.stats import genpareto

from shared.metrics import composite_f1_at_threshold


def three_sigma_threshold(scores, k=3.0):
    """mean + k * std of the clean score distribution."""
    scores = np.asarray(scores, dtype=np.float64).ravel()
    return float(scores.mean() + k * scores.std())


def pot_threshold(scores, q=1e-3, init_percentile=98.0, min_exceedances=25):
    """Peaks-Over-Threshold extreme-value quantile (Siffer et al. 2017 SPOT
    formula): fit a Generalized Pareto Distribution to the exceedances over
    an initial high percentile ``u`` of the clean scores, then solve for the
    score level whose tail exceedance probability is ``q``:

        zq = u + (sigma / xi) * ((q * n / Nu) ** (-xi) - 1)   [xi != 0]
        zq = u - sigma * log(q * n / Nu)                       [xi == 0]

    where n is the sample size, Nu the exceedance count, (xi, sigma) the
    fitted GPD shape/scale. Falls back to ``three_sigma_threshold`` if there
    aren't enough exceedances to fit a tail, the GPD fit doesn't converge, or
    the resulting quantile is non-finite.

    Returns
    -------
    (threshold, info) -- info records which method actually produced the
    threshold and the fit diagnostics, for logging/telemetry.
    """
    scores = np.asarray(scores, dtype=np.float64).ravel()
    n = len(scores)
    u = float(np.percentile(scores, init_percentile))
    exceedances = scores[scores > u] - u
    Nu = len(exceedances)

    if Nu < min_exceedances:
        return three_sigma_threshold(scores), {
            'method': '3sigma_fallback', 'reason': 'too_few_exceedances',
            'n_exceedances': int(Nu), 'u': u,
        }

    try:
        xi, _, sigma = genpareto.fit(exceedances, floc=0.0)
    except Exception as exc:
        return three_sigma_threshold(scores), {
            'method': '3sigma_fallback', 'reason': f'gpd_fit_failed: {exc}', 'u': u,
        }

    ratio = q * n / Nu
    zq = (u - sigma * np.log(ratio)) if abs(xi) < 1e-8 else (
        u + (sigma / xi) * (ratio ** (-xi) - 1.0)
    )

    if not np.isfinite(zq):
        return three_sigma_threshold(scores), {
            'method': '3sigma_fallback', 'reason': 'non_finite_quantile',
            'u': u, 'xi': float(xi), 'sigma': float(sigma), 'n_exceedances': int(Nu),
        }

    return float(zq), {
        'method': 'pot', 'u': u, 'xi': float(xi), 'sigma': float(sigma),
        'n_exceedances': int(Nu), 'q': q, 'n': n,
    }


def frozen_threshold_report(y_scores_clean_train, y_true_test, y_scores_test,
                             q=1e-3, init_percentile=98.0, clean_train_labels=None):
    """POT + 3-sigma thresholds calibrated on ``y_scores_clean_train``, plus
    each's composite-F1 (Garg et al. 2021) transferred onto test at that
    fixed threshold. One shared call site for every arm (CMA-ES, GA-RF, the
    naive/null baselines) so headline F1 is computed identically regardless
    of which arm produced the score.

    ``clean_train_labels`` : optional real 0/1 labels, same length as
    ``y_scores_clean_train``. Filters to label==0 before fitting either
    threshold -- for splits where "clean train" still contains real
    anomalies (e.g. chron_train), unfiltered exceedances bias the GPD tail
    toward the anomalies' own score level. No-op if None or all-zero."""
    y_scores_clean_train = np.asarray(y_scores_clean_train, dtype=np.float64).ravel()
    if clean_train_labels is not None:
        normal_mask = np.asarray(clean_train_labels).ravel() == 0
        if normal_mask.any() and not normal_mask.all():
            y_scores_clean_train = y_scores_clean_train[normal_mask]
    thresh_pot, pot_info = pot_threshold(y_scores_clean_train, q=q, init_percentile=init_percentile)
    thresh_3sigma = three_sigma_threshold(y_scores_clean_train)
    f1_pot, _, _ = composite_f1_at_threshold(y_true_test, y_scores_test, thresh_pot)
    f1_3sigma, _, _ = composite_f1_at_threshold(y_true_test, y_scores_test, thresh_3sigma)
    return {
        'frozen_threshold_pot': thresh_pot,
        'frozen_threshold_3sigma': thresh_3sigma,
        'pot_fit_info': pot_info,
        'test_f1_transfer_pot_clean': f1_pot,
        'test_f1_transfer_3sigma_clean': f1_3sigma,
    }


def select_headline_f1(threshold_policy, contaminated_f1, report):
    """Pick which threshold policy's F1 becomes an arm's headline best_f1.
    ``report`` is a ``frozen_threshold_report()`` dict; ``contaminated_f1``
    is the arm's own composite-F1-on-train result."""
    by_policy = {
        'composite_f1_train': contaminated_f1,
        'pot_clean': report['test_f1_transfer_pot_clean'],
        '3sigma_clean': report['test_f1_transfer_3sigma_clean'],
    }
    if threshold_policy not in by_policy:
        raise ValueError(
            f"threshold_policy must be one of {list(by_policy)}, got {threshold_policy!r}."
        )
    return by_policy[threshold_policy]
