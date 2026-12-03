"""Layer 1 -- Search Space / Encodings.

Each encoding declares the optimisation dimensionality, the initial mean/step
size, any CMA-ES variant options, and a ``decode`` that maps the raw CMA-ES
vector ``x`` to the parameter dict its paired combinator consumes:

    * LinearEncoding              (d = M,          top-k softmax decode, continuous weights)
    * ThresholdAugmentedEncoding  (d = 2M,         weights + per-detector tau)
    * PolynomialEncoding          (d = M + C(M,2), continuous ExplicitGES weights + pairwise coeffs)
    * InteractionOnlyEncoding     (d = C(M,2),     polynomial stage 2 -- w frozen, block-coordinate fit)
"""
from itertools import combinations

import numpy as np
from scipy.special import expit


def _softmax(x):
    z = x - np.max(x)  # after the shift, exp(0)=1 so the sum needs no epsilon guard
    e = np.exp(z)
    return e / np.sum(e)


def _cap_weight_share(w, max_share, eligible=None):
    """Water-fill redistribution: clamp entries above max_share down to it,
    redistributing the excess among entries not (yet) at the cap.

    eligible : optional bool mask -- the true top-k selection, overriding
        w's own nonzero pattern for eligibility. Needed because a selected
        detector's share can underflow to exactly 0.0 in float64 before
        capping runs (e.g. one raw CMA-ES score far ahead of the rest);
        inferring eligibility from w alone would then see only 1 "eligible"
        detector, treat the cap as infeasible, and hand it 100% of the
        weight -- the opposite of what the cap is for.

    Falls back to a uniform split across eligible entries if max_share is
    infeasibly tight (max_share * n_eligible < 1).
    """
    w = np.asarray(w, dtype=np.float64).copy()
    nonzero = np.asarray(eligible, dtype=bool) if eligible is not None else (w > 1e-12)
    n_nonzero = int(nonzero.sum())
    if n_nonzero == 0 or max_share is None:
        return w
    if max_share * n_nonzero < 1.0 - 1e-9:
        w[nonzero] = 1.0 / n_nonzero
        w[~nonzero] = 0.0
        return w

    capped = np.zeros_like(w, dtype=bool)
    for _ in range(n_nonzero):
        over = nonzero & ~capped & (w > max_share + 1e-12)
        if not over.any():
            break
        excess = float((w[over] - max_share).sum())
        w[over] = max_share
        capped |= over
        free = nonzero & ~capped
        if not free.any():
            break
        free_mass = float(w[free].sum())
        if free_mass > 1e-12:
            w[free] = w[free] + excess * (w[free] / free_mass)
        else:
            w[free] = excess / int(free.sum())  # nothing to split proportionally to
    return w


def explicit_ges(x, k, max_share=None):
    """ExplicitGES decoding: softmax -> rank-based trim to the k
    highest-softmax detectors -> round & redistribute to integer counts
    summing to k (largest remainder).

    Parameters
    ----------
    x : array_like, shape (M,) -- raw weight dimensions from CMA-ES.
    k : int -- target ensemble size (bounds maximum complexity).
    max_share : float, optional -- cap any single detector's final share.
    """
    x = np.asarray(x, dtype=np.float64)
    M = len(x)

    soft = _softmax(x)

    if k < M:
        keep = np.argpartition(-soft, k - 1)[:k]
        selected = np.zeros(M, dtype=bool)
        selected[keep] = True
        w = np.zeros(M)
        w[keep] = soft[keep]
        w = w / w.sum()
    else:
        selected = np.ones(M, dtype=bool)
        w = soft

    raw = w * k
    counts = np.floor(raw).astype(int)
    remainder = int(k - counts.sum())
    if remainder > 0:
        frac = raw - np.floor(raw)
        frac[w <= 0.0] = -1.0  # only redistribute among surviving detectors
        top = np.argsort(-frac)[:remainder]
        counts[top] += 1
    w_out = counts / counts.sum()
    return _cap_weight_share(w_out, max_share, eligible=selected)


def explicit_ges_continuous(x, k, max_share=None):
    """Continuous-weight ExplicitGES: same top-k selection as explicit_ges,
    but returns renormalised softmax shares directly instead of rounding to
    multiples of 1/k. Used unconditionally by PolynomialEncoding.
    """
    x = np.asarray(x, dtype=np.float64)
    M = len(x)

    soft = _softmax(x)

    if k < M:
        keep = np.argpartition(-soft, k - 1)[:k]
        selected = np.zeros(M, dtype=bool)
        selected[keep] = True
        w = np.zeros(M)
        w[keep] = soft[keep]
        w = w / w.sum()
    else:
        selected = np.ones(M, dtype=bool)
        w = soft

    return _cap_weight_share(w, max_share, eligible=selected)


class LinearEncoding:
    """Linear encoding with top-k softmax decoding (Config A, Section 4.3.1).
    d = M, full covariance.

    continuous=True (default, as in the thesis) keeps the renormalised
    softmax shares of the k kept detectors; continuous=False snaps them to
    multiples of 1/k as ExplicitGES does.
    """

    def __init__(self, M, k, continuous=True, max_weight_share=None):
        self.M = M
        self.k = k
        self.dim = M
        self.sigma0 = 0.5
        self.cma_opts = {}
        self.n_pairs = 0
        self.continuous = continuous
        self.max_weight_share = max_weight_share

    def x0(self):
        return np.zeros(self.dim)  # uniform softmax; rank trim breaks the tie

    def decode(self, x):
        decode_fn = explicit_ges_continuous if self.continuous else explicit_ges
        return {'w': decode_fn(x[:self.M], self.k, max_share=self.max_weight_share)}


class ThresholdAugmentedEncoding:
    """Threshold-augmented encoding (Config B). d = 2M, full covariance.

    First M dims: aggregation weights (ExplicitGES). Next M dims:
    per-detector activation thresholds tau_i for the soft-threshold
    combinator.
    """

    def __init__(self, M, k, tau_init, tau_lo=None, tau_hi=None, continuous=True,
                 max_weight_share=None, bound_tau=True, tau_sigma_ratio=1.0):
        self.M = M
        self.k = k
        self.dim = 2 * M
        self.sigma0 = 0.5
        self.cma_opts = {}
        if tau_sigma_ratio != 1.0:
            self.cma_opts['CMA_stds'] = np.concatenate(
                [np.ones(M), np.full(M, float(tau_sigma_ratio))])
        self.n_pairs = 0
        self.tau_init = np.asarray(tau_init, dtype=np.float64)
        self.tau_lo = np.zeros(M) if tau_lo is None else np.asarray(tau_lo, dtype=np.float64)
        self.tau_hi = np.ones(M) if tau_hi is None else np.asarray(tau_hi, dtype=np.float64)
        self.continuous = continuous
        self.max_weight_share = max_weight_share
        self.bound_tau = bound_tau
        self.tau_sigma_ratio = tau_sigma_ratio

    def x0(self):
        if not self.bound_tau:
            return np.concatenate([np.zeros(self.M), self.tau_init])
        # weight dims at zero; tau dims: raw pre-squash coordinate whose
        # sigmoid lands on tau_init (the data-driven median).
        span = self.tau_hi - self.tau_lo
        frac = np.clip((self.tau_init - self.tau_lo) / span, 1e-6, 1.0 - 1e-6)
        raw_tau0 = np.log(frac / (1.0 - frac))   # logit, inverse of expit
        return np.concatenate([np.zeros(self.M), raw_tau0])

    def decode(self, x):
        decode_fn = explicit_ges_continuous if self.continuous else explicit_ges
        w = decode_fn(x[:self.M], self.k, max_share=self.max_weight_share)
        raw_tau = np.asarray(x[self.M:], dtype=np.float64)
        if not self.bound_tau:
            return {'w': w, 'tau': raw_tau}
        tau = self.tau_lo + (self.tau_hi - self.tau_lo) * expit(raw_tau)
        # Excluded detectors have no tau gradient; report the fixed init
        # instead of the free dimension's arbitrary resting value.
        tau = np.where(w > 0.0, tau, self.tau_init)
        return {'w': w, 'tau': tau}


class PolynomialEncoding:
    """Polynomial interaction encoding (Config C). d = M + C(M,2),
    full-covariance CMA-ES by default.

    First M dims: continuous ExplicitGES weights. Remaining C(M,2) dims:
    one coefficient per unordered detector pair, tanh-squashed to (-1, 1)
    at decode time. full_covariance=False switches to sep-CMA-ES (diagonal
    covariance) -- cheaper ablation arm, forgoes the correlation heatmap.
    """

    def __init__(self, M, k, full_covariance=True):
        self.M = M
        self.k = k
        self.pairs = list(combinations(range(M), 2))
        self.n_pairs = len(self.pairs)
        self.dim = M + self.n_pairs
        self.sigma0 = 0.3
        self.cma_opts = {} if full_covariance else {'CMA_diagonal': True}

    def x0(self):
        return np.zeros(self.dim)  # weights -> uniform; interactions start at 0

    def decode(self, x):
        w = explicit_ges_continuous(x[:self.M], self.k)
        W_int = np.tanh(np.asarray(x[self.M:], dtype=np.float64))
        return {'w': w, 'W_int': W_int}


class InteractionOnlyEncoding:
    """Stage 2 of the block-coordinate polynomial fit. d = C(M,2) -- only
    interaction coefficients are searched; weights w are frozen from stage 1
    (a plain linear CMA-ES run). Keeps the L1 gradient's step size from
    coupling with the weight block's.
    """

    def __init__(self, M, k, pairs, w_fixed, full_covariance=True):
        self.M = M
        self.k = k
        self.pairs = pairs
        self.n_pairs = len(pairs)
        self.dim = self.n_pairs
        self.w_fixed = np.asarray(w_fixed, dtype=np.float64)
        self.sigma0 = 0.3
        self.cma_opts = {} if full_covariance else {'CMA_diagonal': True}

    def x0(self):
        return np.zeros(self.dim)

    def decode(self, x):
        return {'w': self.w_fixed, 'W_int': np.tanh(np.asarray(x, dtype=np.float64))}
