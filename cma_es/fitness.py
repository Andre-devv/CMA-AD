"""Layer 3 -- Fitness functions.

Objectives: f1_fitness, sigmoid_f1_fitness, profiled_sigmoid_f1_fitness,
ap_surrogate_fitness, range_pr_auc_fitness, vus_pr_fitness. Orthogonal
modifier: l1_penalty.
"""
import numpy as np
from sklearn.metrics import average_precision_score
from scipy.special import expit  # numerically stable logistic sigmoid

from shared.metrics import f1_score, adjust_predicts, best_f1_linspace, composite_f1_best
from shared.utils.vus_utils import find_length, metricor

_EPS = 1e-8


def _minmax(scores):
    """Map an arbitrary score vector to [0, 1]; flat input maps to all-0.5."""
    s = np.asarray(scores, dtype=np.float64)
    lo, hi = float(s.min()), float(s.max())
    if hi - lo < _EPS:
        return np.full_like(s, 0.5)
    return (s - lo) / (hi - lo)


def _threshold_search_f1(y_scores, y_true):
    """Exact best F1 over all decision thresholds (O(N log N)), plus the
    achieving threshold.

    Returns
    -------
    (best_f1, best_threshold)
    """
    s = np.asarray(y_scores, dtype=np.float64)
    y = np.asarray(y_true, dtype=bool).ravel()
    order = np.argsort(-s, kind="stable")
    s_desc = s[order]
    y_desc = y[order]

    tp = np.cumsum(y_desc)
    fp = np.cumsum(~y_desc)
    n_pos = tp[-1]

    # score >= t only changes at the end of each tied-score block.
    cut = np.flatnonzero(np.append(s_desc[1:] != s_desc[:-1], True))
    prec = tp[cut] / (tp[cut] + fp[cut] + 0.00001)
    rec = tp[cut] / (n_pos + 0.00001)
    f1 = 2.0 * prec * rec / (prec + rec + 0.00001)
    best = int(cut[np.argmax(f1)])

    if best + 1 < len(s_desc):
        thresh = 0.5 * (s_desc[best] + s_desc[best + 1])
    else:
        thresh = float(s_desc[best])   # include-everything cut
    best_f1, *_ = f1_score((s >= thresh).astype(int), np.asarray(y_true))
    return float(best_f1), float(thresh)


def _threshold_search_f1_adjusted(y_scores, y_true, n_splits=1000):
    """Point-adjusted best-F1 over a threshold sweep, plus the achieving cut.

    Returns
    -------
    (best_f1, best_threshold)
    """
    f1, _prec, _rec, _pred, _lab, thr = best_f1_linspace(
        y_scores, y_true, n_splits=n_splits, segment_adjust=True, f1_type='standard')
    return float(f1), float(thr)


def f1_fitness(scores, y_true, n_splits=1000):
    """Composite event F1 (Garg et al. 2021) over a threshold sweep --
    matches GA-Ens's default fitness_metric='f1'."""
    best_f1, _ = composite_f1_best(y_true, scores, n_splits=n_splits)
    return float(best_f1)


def sigmoid_f1_fitness(scores, y_true, beta=10.0, eta=0.5):
    """Sigmoid-F1 smooth surrogate (Benedict et al.). Each timestep
    contributes a soft membership sigma(beta*(s-eta)) instead of a hard
    decision; as beta -> inf this recovers hard F1.

    Parameters
    ----------
    beta : float -- sigmoid slope; larger = sharper = closer to true F1 (but flatter).
    eta : float -- soft operating point, in the [0, 1] normalised-score space.
    """
    s = _minmax(scores)
    y = np.asarray(y_true, dtype=np.float64)

    y_soft = expit(beta * (s - eta))           # soft anomaly memberships in [0, 1]
    tp = float(np.sum(y_soft * y))
    fp = float(np.sum(y_soft * (1.0 - y)))
    fn = float(np.sum((1.0 - y_soft) * y))

    precision = tp / (tp + fp + _EPS)
    recall = tp / (tp + fn + _EPS)
    f1 = 2.0 * precision * recall / (precision + recall + _EPS)
    return float(f1)


def profiled_sigmoid_f1_fitness(scores, y_true, beta=10.0, max_breakpoints=200):
    """Sigmoid-F1 with eta profiled out exactly, per candidate, per
    evaluation ("Sigmoid-F1" in the thesis, Section 4.4.2).

    Parameters
    ----------
    beta : float -- sigmoid slope (as in sigmoid_f1_fitness).
    max_breakpoints : int -- cost gate before falling back to a fixed-seed subsample.
    """
    s = _minmax(scores)
    y = np.asarray(y_true, dtype=np.float64)

    u = np.unique(s)
    if u.size < 2:
        breakpoints = np.array([0.5])       # flat/degenerate score vector
    else:
        breakpoints = 0.5 * (u[:-1] + u[1:])   # midpoints between consecutive distinct scores
    if breakpoints.size > max_breakpoints:
        rng = np.random.default_rng(0)                  # fixed seed, see notes
        breakpoints = breakpoints[
            rng.choice(breakpoints.size, size=max_breakpoints, replace=False)]

    gate = expit(beta * (s[None, :] - breakpoints[:, None]))   # (K, N)
    tp = gate @ y
    fp = gate @ (1.0 - y)
    fn = (1.0 - gate) @ y

    precision = tp / (tp + fp + _EPS)
    recall = tp / (tp + fn + _EPS)
    f1 = 2.0 * precision * recall / (precision + recall + _EPS)
    return float(f1.max())


def ap_surrogate_fitness(scores, y_true, margin=0.05, max_pairs=1_000_000):
    """Pairwise squared hinge ("pairwise hinge" in the thesis, Eq. 4.6):

        fitness = - mean_{(p, n) in P x N} max(0, margin - (s_p - s_n))^2

    on min-max normalised scores. Every anomalous/normal pair counts equally,
    so this is a smooth surrogate for ROC-AUC rather than for average
    precision. The key 'ap' is kept for compatibility with the stored run
    configurations.

    Parameters
    ----------
    margin : float -- required separation in the normalised [0, 1] score space.
    max_pairs : int -- cost gate before falling back to a fixed-seed Monte Carlo subsample.
    """
    s = _minmax(scores)
    y = np.asarray(y_true).astype(bool).ravel()
    pos, neg = s[y], s[~y]
    if pos.size == 0 or neg.size == 0:
        return 0.0

    if pos.size * neg.size <= max_pairs:
        diff = pos[:, None] - neg[None, :]              # (N+, N-) exact
    else:
        rng = np.random.default_rng(0)                  # fixed seed, see notes
        diff = (pos[rng.integers(0, pos.size, size=max_pairs)]
                - neg[rng.integers(0, neg.size, size=max_pairs)])

    violation = np.maximum(0.0, margin - diff)
    return -float(np.mean(violation ** 2))


def pr_auc_fitness(scores, y_true):
    """Exact PR-AUC (average precision); 'ap' is its smooth surrogate."""
    y = np.asarray(y_true, dtype=int).ravel()
    if y.sum() == 0 or y.sum() == y.size:
        return 0.0
    return float(average_precision_score(y, np.asarray(scores, dtype=np.float64).ravel()))


def range_pr_auc_fitness(scores, y_true, buffer=None):
    """Range-AUC-PR (Paparrizos et al.) at a single fixed buffer length --
    the "train-cheap" half of the range-aware design.

    Parameters
    ----------
    buffer : int, optional -- fixed window length; the pipeline driver supplies
        the ACF-estimated dominant seasonal period (estimate_buffer_length).
        Falls back to max(10, min(1000, N // 10)) if None.
    """
    y = np.asarray(y_true, dtype=int).ravel()
    if y.sum() == 0 or y.sum() == y.size:
        return 0.0                                       # range metrics undefined
    s = _minmax(scores)
    if buffer is None:
        buffer = max(10, min(1000, y.size // 10))
    _, ap_range, *_ = metricor().RangeAUC(
        labels=y, score=s, window=int(buffer), plot_ROC=True
    )
    return float(ap_range)


def vus_pr_fitness(scores, y_true, buffer=None, stride=1):
    """Full VUS-PR as a training objective (the same metric used for
    evaluation). Expensive; not used in the thesis, which trains on
    range_pr_auc at a single buffer instead.

    Parameters
    ----------
    buffer : int, optional -- max window length swept; falls back to
        max(10, min(1000, N // 10)) if None.
    stride : int -- sweep every stride-th buffer instead of every one (default
        1 = exact dense sweep, matching the evaluation-time metric).
    """
    y = np.asarray(y_true, dtype=int).ravel()
    if y.sum() == 0 or y.sum() == y.size:
        return 0.0                                       # range metrics undefined
    s = _minmax(scores)
    if buffer is None:
        buffer = max(10, min(1000, y.size // 10))
    vus_pr = metricor().RangeAUC_volume(
        labels_original=y, score=s, windowSize=int(buffer), stride=max(1, int(stride)),
    )[-1]
    return float(vus_pr)


def estimate_buffer_length(series):
    """Dominant-period buffer for the range-aware fitness and for VUS, via the
    autocorrelation estimator (find_length) RAMSeS uses. A multivariate
    (features, time) array is reduced to its first dimension, as in TSB-AD --
    concatenating all sensors gives no usable period. Capped at 1/20 of the
    series length, so the widest VUS buffer (2x) covers at most 10% of it."""
    s = np.asarray(series, dtype=np.float64)
    if s.ndim > 1:
        s = s[0]
    return max(1, min(int(find_length(s)), len(s) // 20))


def l1_penalty(params):
    """The L1 term of the orthogonal sparsity modifier: composed as
    f(x) = A(x) - lambda*||w||_1. Applies only to the polynomial
    encoding's interaction coefficients W_int, never to w or tau."""
    W_int = params.get('W_int')
    if W_int is None:
        return 0.0
    return float(np.sum(np.abs(W_int)))


def make_fitness(name, beta=10.0, eta=0.5, margin=0.05, max_pairs=1_000_000,
                  buffer=None, max_breakpoints=200, vus_stride=1):
    """Return a fitness(scores, y_true) -> float callable for the optimiser.

    Parameters
    ----------
    name : {'f1', 'sigmoid_f1', 'profiled_sigmoid_f1', 'ap', 'pr_auc', 'range_pr_auc', 'vus_pr'}
        Training objective.
    beta, eta : sigmoid-F1 slope/operating point ('sigmoid_f1' only; eta is
        re-optimised exactly for 'profiled_sigmoid_f1', not a parameter there).
    margin, max_pairs : AP-surrogate margin / pair-count cost gate ('ap' only).
    buffer : int, optional -- fixed buffer ('range_pr_auc') or max buffer swept ('vus_pr').
    max_breakpoints : int -- breakpoint-count cost gate ('profiled_sigmoid_f1' only).
    vus_stride : int -- buffer stride ('vus_pr' only). Default 1 = exact dense sweep.
    """
    if name == 'f1':
        return lambda scores, y_true: f1_fitness(scores, y_true)
    if name == 'sigmoid_f1':
        return lambda scores, y_true: sigmoid_f1_fitness(scores, y_true, beta=beta, eta=eta)
    if name == 'profiled_sigmoid_f1':
        return lambda scores, y_true: profiled_sigmoid_f1_fitness(
            scores, y_true, beta=beta, max_breakpoints=max_breakpoints
        )
    if name == 'ap':
        return lambda scores, y_true: ap_surrogate_fitness(
            scores, y_true, margin=margin, max_pairs=max_pairs
        )
    if name == 'pr_auc':
        return lambda scores, y_true: pr_auc_fitness(scores, y_true)
    if name == 'range_pr_auc':
        return lambda scores, y_true: range_pr_auc_fitness(scores, y_true, buffer=buffer)
    if name == 'vus_pr':
        return lambda scores, y_true: vus_pr_fitness(scores, y_true, buffer=buffer, stride=vus_stride)
    if name == 'vus_roc':
        raise ValueError(
            "VUS-ROC is not implemented as a training objective. Use "
            "fitness='vus_pr' (full VUS-PR) or 'range_pr_auc' (single "
            "buffer, cheaper) as the range-aware training signal."
        )
    raise ValueError(
        f"Unknown fitness {name!r}; implemented objectives are "
        "'f1', 'sigmoid_f1', 'profiled_sigmoid_f1', 'ap', 'pr_auc', 'range_pr_auc', "
        "and 'vus_pr'."
    )
