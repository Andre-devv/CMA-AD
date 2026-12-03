"""Layer 2 -- Combinators.

Each combinator exposes ``combine(S, params) -> s_hat`` where ``S`` is the
(N, M) matrix of standardised detector scores (Eq. 4.1) and ``params`` is the
decoded parameter dict from its paired encoding -- the realisation of the
ensemble function g_theta.
"""
import numpy as np
from scipy.special import expit  # numerically stable logistic sigmoid


class LinearCombinator:
    """s_hat = sum_i w_i * s_i. Additive, fully interpretable."""

    def combine(self, S, params):
        return S @ params['w']


class SoftThresholdCombinator:
    """Per-detector sigmoid gate before the weighted sum.

        s_hat = sum_i w_i * s_i * sigma(beta * (s_i - tau_i))

    Suppresses each detector below its learned tau_i while keeping the
    pathway smooth in tau. beta is a fixed hyperparameter.
    """

    def __init__(self, beta=10.0):
        self.beta = beta

    def combine(self, S, params):
        w = params['w']
        tau = params['tau']
        gate = expit(self.beta * (S - tau[None, :]))   # (N, M)
        return (S * gate) @ w


class PolynomialCombinator:
    """s_hat = sum_i w_i*s_i + tanh(sum_{i<j} w_ij*s_i*s_j).
    Positive w_ij is a soft conjunction, negative is inhibitory.
    """

    def __init__(self, pairs):
        self.pairs = pairs                 # list of (i, j) with i < j
        # Single-entry cache, identity-compared (a recycled id() can never alias it).
        self._cache_S = None
        self._cache_products = None

    def _pair_products(self, S):
        if self._cache_S is S:
            return self._cache_products
        if self.pairs:
            i_idx = np.fromiter((i for i, _ in self.pairs), dtype=int)
            j_idx = np.fromiter((j for _, j in self.pairs), dtype=int)
            # The pair products use scores clipped to [0, 1], so a pair only
            # interacts where both standardised scores lie above the training
            # median, and a large test score cannot grow quadratically through
            # the product. The linear part uses the unclipped scores.
            S_clipped = np.clip(S, 0.0, 1.0)
            products = S_clipped[:, i_idx] * S_clipped[:, j_idx]  # (N, n_pairs)
        else:
            products = np.zeros((S.shape[0], 0), dtype=S.dtype)
        self._cache_S = S
        self._cache_products = products
        return products

    def combine(self, S, params):
        linear = S @ params['w']
        W_int = params.get('W_int')
        if W_int is None or len(self.pairs) == 0:
            return linear
        interaction = self._pair_products(S) @ W_int
        return linear + np.tanh(interaction)
