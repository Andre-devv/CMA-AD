"""Configuration factory -- the three coupled encoding/combinator stacks.

The encoding and combinator layers do not interchange freely: each combinator
consumes parameters only its paired encoding supplies. This module builds
the three coherent configurations:

    Config A  'linear'      LinearEncoding             + LinearCombinator
    Config B  'threshold'   ThresholdAugmentedEncoding + SoftThresholdCombinator
    Config C  'polynomial'  PolynomialEncoding         + PolynomialCombinator

The fitness layer is orthogonal and composes with any of them.
"""
import numpy as np

from cma_es.encodings import (
    LinearEncoding,
    ThresholdAugmentedEncoding,
    PolynomialEncoding,
)
from cma_es.combinators import (
    LinearCombinator,
    SoftThresholdCombinator,
    PolynomialCombinator,
)


def _default_k(M):
    """Target ensemble size: bound complexity at roughly half the pool."""
    return max(1, int(round(M / 2.0)))


def make_config(config, M, train_scores=None, k=None, gate_beta=10.0,
                 full_covariance=True, max_weight_share=None, bound_tau=True,
                 tau_sigma_ratio=1.0, tau_bound_scores=None,
                 tau_bound_percentile=(15.0, 85.0), continuous=True):
    """Build a coupled (encoding, combinator) pair.

    Parameters
    ----------
    config : {'linear', 'threshold', 'polynomial'}
        Which of the three coherent configurations (A/B/C) to build.
    M : int
        Number of base detectors.
    train_scores : np.ndarray, optional
        (N, M) training score matrix, used by the threshold-augmented config to
        initialise each tau_i at detector i's median score.
    k : int, optional
        ExplicitGES target ensemble size; defaults to ~M/2.
    gate_beta : float
        Steepness of the soft-threshold combinator's sigmoid gate (Config B).
    full_covariance : bool
        Config C only: use full-covariance CMA-ES (default, matching
        Configs A/B) instead of sep-CMA-ES (the cheaper ablation arm --
        set to False to use it). Ignored for configs A/B, which always
        use full covariance. See ``PolynomialEncoding`` for the tradeoff.
    max_weight_share : float, optional
        Configs A/B only. Caps any single detector's final weight share --
        see encodings._cap_weight_share. Default None (no cap). Ignored for
        config='polynomial'.
    bound_tau : bool
        Config B only. Sigmoid-squash tau onto the train-score range.
        Default True.
    tau_sigma_ratio : float
        Config B, bound_tau=True only. CMA-ES step multiplier for the tau
        block vs the weight block. Default 1.0.
    tau_bound_scores : np.ndarray, optional
        Config B, bound_tau=True only. Extra (N', M) scores pooled with
        train_scores for tau_lo/tau_hi. Default None.
    tau_bound_percentile : (float, float) or None
        Config B, bound_tau=True only. Percentile band (of train_scores,
        pooled with tau_bound_scores if given) for tau_lo/tau_hi, replacing
        the min/max +margin bound. Default (15.0, 85.0); None reproduces the
        min/max bound.
    continuous : bool
        Configs A/B only. True (default, as in the thesis) uses the
        renormalised softmax shares of the k kept detectors directly
        (explicit_ges_continuous); False snaps them to multiples of 1/k
        (explicit_ges). Ignored for config='polynomial' (always continuous).
    """
    if k is None:
        k = _default_k(M)
    if not (1 <= k <= M):
        raise ValueError(f"k must satisfy 1 <= k <= M (M={M}), got k={k}")

    if config == 'linear':
        return LinearEncoding(M, k, continuous=continuous,
                              max_weight_share=max_weight_share), LinearCombinator()

    if config == 'threshold':
        if train_scores is not None:
            S = np.asarray(train_scores, dtype=np.float64)
            tau_init = np.median(S, axis=0)
            bound_pool = S
            if tau_bound_scores is not None:
                bound_pool = np.concatenate(
                    [S, np.asarray(tau_bound_scores, dtype=np.float64)], axis=0)
            if tau_bound_percentile is not None:
                lo_pct, hi_pct = tau_bound_percentile
                score_lo = np.percentile(bound_pool, lo_pct, axis=0)
                score_hi = np.percentile(bound_pool, hi_pct, axis=0)
            else:
                score_lo = bound_pool.min(axis=0)
                score_hi = bound_pool.max(axis=0)
        else:
            tau_init = np.full(M, 0.5)
            score_lo = np.zeros(M)
            score_hi = np.ones(M)
        # Saturation margin only applies to
        # the min/max bound; percentile bound uses none.
        margin = 0.0 if tau_bound_percentile is not None else 4.0 / gate_beta
        tau_lo = score_lo - margin
        tau_hi = score_hi + margin
        tau_hi = np.where(tau_hi - tau_lo < 1e-8, tau_lo + 1e-6, tau_hi)  # degenerate-band guard
        encoding = ThresholdAugmentedEncoding(M, k, tau_init, tau_lo=tau_lo, tau_hi=tau_hi,
                                              continuous=continuous,
                                              max_weight_share=max_weight_share,
                                              bound_tau=bound_tau,
                                              tau_sigma_ratio=tau_sigma_ratio)
        return encoding, SoftThresholdCombinator(beta=gate_beta)

    if config == 'polynomial':
        encoding = PolynomialEncoding(M, k, full_covariance=full_covariance)
        return encoding, PolynomialCombinator(encoding.pairs)

    raise ValueError(
        f"Unknown config {config!r}; choose 'linear', 'threshold', or 'polynomial'."
    )
