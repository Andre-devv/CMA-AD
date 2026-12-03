"""Config B (threshold) gate mechanism -- numerical core.

Regression coverage for the "binary switch" finding: without this fix, tau
degenerates into a second, redundant on/off switch alongside w instead of a
genuine per-point threshold (see cmaes_ensemble's tau_bound_percentile
entry).

Everything here runs on synthetic score matrices via make_config/
optimize_ensemble directly (the numerical core, no datasets or trained
models) -- see tests/test_threshold_pipeline.py for cmaes_ensemble-level
plumbing (val fold, tau_bound_extend, telemetry) instead.

Run (from the repo root):  python -m tests.test_threshold_gate
"""
import sys

import numpy as np
from scipy.special import expit

from cma_es import (
    ThresholdAugmentedEncoding,
    make_config,
    optimize_ensemble,
)

_FAILURES = []


def check(section_name, name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        _FAILURES.append(f"{section_name}: {name} {detail}")


def section(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


def _mid_fraction(s, tau, beta):
    """Fraction of points whose gate value is genuinely graded (not
    saturated near 0 or 1) -- the same effective-share diagnostic used to
    find and verify the fix."""
    gate = expit(beta * (np.asarray(s) - tau))
    return float(np.mean((gate >= 0.05) & (gate <= 0.95)))


# ---------------------------------------------------------------------------
# 1. make_config -- tau_lo/tau_hi bound math
# ---------------------------------------------------------------------------

def test_tau_bound_math():
    section("make_config -- tau_lo/tau_hi bound math")
    rng = np.random.default_rng(11)
    N, M, gate_beta = 2000, 4, 10.0
    margin = 4.0 / gate_beta
    S = rng.exponential(scale=1.0, size=(N, M))

    enc_mm, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                             tau_bound_percentile=None)
    check("bound", "min/max bound: tau_lo == score.min - margin",
          np.allclose(enc_mm.tau_lo, S.min(axis=0) - margin))
    check("bound", "min/max bound: tau_hi == score.max + margin",
          np.allclose(enc_mm.tau_hi, S.max(axis=0) + margin))

    enc_pct, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                              tau_bound_percentile=(15.0, 85.0))
    check("bound", "percentile bound: tau_lo == p15, no margin",
          np.allclose(enc_pct.tau_lo, np.percentile(S, 15, axis=0)))
    check("bound", "percentile bound: tau_hi == p85, no margin",
          np.allclose(enc_pct.tau_hi, np.percentile(S, 85, axis=0)))
    check("bound", "make_config's own default matches the concluded fix ((15, 85))",
          np.allclose(make_config('threshold', M, train_scores=S)[0].tau_lo, enc_pct.tau_lo))

    # Degenerate-band guard: a constant-score detector must not collapse
    # tau_hi <= tau_lo (would divide by a zero-width band downstream).
    S_const = S.copy()
    S_const[:, 0] = 3.0
    enc_deg, _ = make_config('threshold', M, train_scores=S_const, gate_beta=gate_beta,
                              tau_bound_percentile=(15.0, 85.0))
    check("bound", "degenerate-band guard: tau_hi > tau_lo even for a constant detector",
          enc_deg.tau_hi[0] > enc_deg.tau_lo[0])

    # tau_bound_extend's underlying mechanism: an extra pooled score matrix
    # widens the min/max bound (see tests/test_threshold_pipeline.py for the
    # cmaes_ensemble-level tau_bound_extend wiring that supplies this pool).
    extra = S[:1, :] + 100.0  # far outside S's own range
    enc_ext, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                              tau_bound_percentile=None, tau_bound_scores=extra)
    check("bound", "tau_bound_scores pools into the min/max bound",
          np.all(enc_ext.tau_hi >= extra[0] - 1e-9))


# ---------------------------------------------------------------------------
# 2. The actual regression: worst case for each bound mode
# ---------------------------------------------------------------------------

def test_gate_saturation_regression():
    section("Gate saturation -- min/max bound vs. percentile bound worst case")
    rng = np.random.default_rng(11)
    N, M, gate_beta = 2000, 4, 10.0
    S = rng.exponential(scale=1.0, size=(N, M))

    enc_mm, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                             tau_bound_percentile=None)
    enc_pct, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                              tau_bound_percentile=(15.0, 85.0))

    # CMA-ES is free to push tau to either edge of [tau_lo, tau_hi] -- that
    # is exactly what it does under rank-based fitness (AP/VUS-PR reward a
    # clean split over a soft blend). So the bound's OWN edge is the
    # relevant worst case, not some arbitrary tau value.
    det = 0
    mm_edge_mid = _mid_fraction(S[:, det], enc_mm.tau_lo[det], gate_beta)
    pct_edge_mid = _mid_fraction(S[:, det], enc_pct.tau_lo[det], gate_beta)
    check("regression", "min/max bound: tau at its own edge saturates the gate (<5% graded)",
          mm_edge_mid < 0.05, f"mid_frac={mm_edge_mid:.4f}")
    check("regression", "percentile bound: tau at its own edge still gates >=15% of points",
          pct_edge_mid >= 0.15, f"mid_frac={pct_edge_mid:.4f}")


# ---------------------------------------------------------------------------
# 3. ThresholdAugmentedEncoding.decode -- bound_tau / excluded-detector tau
# ---------------------------------------------------------------------------

def test_decode_behavior():
    section("ThresholdAugmentedEncoding.decode -- bound_tau, excluded-detector tau")
    rng = np.random.default_rng(11)
    N, M, gate_beta = 2000, 4, 10.0
    S = rng.exponential(scale=1.0, size=(N, M))
    enc_pct, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                              tau_bound_percentile=(15.0, 85.0))
    tau_init = np.median(S, axis=0)
    tau_lo, tau_hi = enc_pct.tau_lo, enc_pct.tau_hi
    k = 3  # < M, so decode's top-k trim can deterministically exclude a detector

    enc_bounded = ThresholdAugmentedEncoding(M, k, tau_init, tau_lo=tau_lo, tau_hi=tau_hi,
                                              bound_tau=True)
    enc_unbounded = ThresholdAugmentedEncoding(M, k, tau_init, tau_lo=tau_lo, tau_hi=tau_hi,
                                                bound_tau=False)
    x = rng.normal(scale=50.0, size=enc_bounded.dim)  # deliberately huge raw tau coordinate
    tau_b = enc_bounded.decode(x)['tau']
    tau_u = enc_unbounded.decode(x)['tau']
    check("decode", "bound_tau=True: decoded tau always inside [tau_lo, tau_hi]",
          bool(np.all(tau_b >= tau_lo - 1e-9) and np.all(tau_b <= tau_hi + 1e-9)))
    check("decode", "bound_tau=False: decoded tau equals the raw coordinate (can exceed the bound)",
          np.allclose(tau_u, x[M:]))

    # Excluded-detector tau override (bound_tau=True only): detector 0 is
    # forced out of the top-k selection, so its reported tau must be
    # tau_init, not the free coordinate's arbitrary resting value.
    x_excl = np.zeros(enc_bounded.dim)
    x_excl[0] = -1e6
    params_excl = enc_bounded.decode(x_excl)
    check("decode", "excluded detector (w=0) reports tau_init, not its free coordinate",
          params_excl['w'][0] == 0.0 and np.isclose(params_excl['tau'][0], tau_init[0]))


# ---------------------------------------------------------------------------
# 4. tau_sigma_ratio -- CMA_stds wiring
# ---------------------------------------------------------------------------

def test_tau_sigma_ratio():
    section("ThresholdAugmentedEncoding -- tau_sigma_ratio CMA_stds wiring")
    rng = np.random.default_rng(11)
    N, M, gate_beta = 2000, 4, 10.0
    S = rng.exponential(scale=1.0, size=(N, M))
    enc_pct, _ = make_config('threshold', M, train_scores=S, gate_beta=gate_beta,
                              tau_bound_percentile=(15.0, 85.0))
    tau_init = np.median(S, axis=0)
    tau_lo, tau_hi = enc_pct.tau_lo, enc_pct.tau_hi
    k = 3

    enc_ratio = ThresholdAugmentedEncoding(M, k, tau_init, tau_lo=tau_lo, tau_hi=tau_hi,
                                            tau_sigma_ratio=0.25)
    check("sigma", "tau_sigma_ratio != 1.0 sets CMA_stds (weight block=1, tau block=ratio)",
          'CMA_stds' in enc_ratio.cma_opts
          and np.allclose(enc_ratio.cma_opts['CMA_stds'][:M], 1.0)
          and np.allclose(enc_ratio.cma_opts['CMA_stds'][M:], 0.25))

    enc_noratio = ThresholdAugmentedEncoding(M, k, tau_init, tau_lo=tau_lo, tau_hi=tau_hi,
                                              tau_sigma_ratio=1.0)
    check("sigma", "tau_sigma_ratio == 1.0 leaves CMA_stds unset (shared default step)",
          'CMA_stds' not in enc_noratio.cma_opts)


# ---------------------------------------------------------------------------
# 4b. continuous -- ExplicitGES discrete snapping vs. continuous softmax shares
# ---------------------------------------------------------------------------

def test_continuous_flag():
    section("make_config -- continuous (discrete 1/k snapping vs. continuous shares)")
    rng = np.random.default_rng(11)
    N, M = 2000, 6
    S = rng.exponential(scale=1.0, size=(N, M))
    k = 4
    x_weights = rng.normal(size=M)

    enc_discrete, _ = make_config('threshold', M, train_scores=S, k=k, continuous=False)
    enc_continuous, _ = make_config('threshold', M, train_scores=S, k=k)
    w_disc = enc_discrete.decode(np.concatenate([x_weights, np.zeros(M)]))['w']
    check("continuous", "continuous=False snaps weights to multiples of 1/k",
          np.all(np.isclose(np.round(w_disc * k) / k, w_disc)))
    w_cont = enc_continuous.decode(np.concatenate([x_weights, np.zeros(M)]))['w']
    check("continuous", "default (continuous=True) does not snap to multiples of 1/k",
          not np.all(np.isclose(np.round(w_cont * k) / k, w_cont)))

    # config='linear' gets the same treatment.
    enc_lin_c, _ = make_config('linear', M, train_scores=S, k=k, continuous=True)
    w_lin_c = enc_lin_c.decode(x_weights)['w']
    check("continuous", "config='linear' also respects continuous=True",
          not np.all(np.isclose(np.round(w_lin_c * k) / k, w_lin_c)))


# ---------------------------------------------------------------------------
# 5. End-to-end: default config genuinely gates on a realistic problem
# ---------------------------------------------------------------------------

def _make_problem(seed=0, N=500, M=6, perfect_idx=2):
    """Same shared synthetic problem tests/test_cmaes.py's make_problem
    builds: one planted-perfect detector among noise."""
    rng = np.random.default_rng(seed)
    y = (rng.random(N) < 0.12).astype(int)
    X = rng.random((N, M)).astype(np.float32)
    X[:, perfect_idx] = y.astype(np.float32)
    return X, y, perfect_idx


def test_end_to_end_gate_health():
    section("End-to-end -- default config never degenerates to a saturated gate")
    X_e2e, y_e2e, perfect_idx = _make_problem(seed=3, N=800, M=5)
    X_e2e = X_e2e ** 3  # right-skew; 0/1 label column (perfect_idx) unaffected

    # Uses optimize_ensemble's own default (no tau_bound_percentile passed)
    # so a future regression that reverts the default is caught here.
    params, *_ = optimize_ensemble(
        X_e2e, y_e2e, X_e2e.shape[1], config='threshold', fitness='ap',
        maxiter=150, seed=5,
    )
    active = np.where(params['w'] > 0.0)[0]
    mid_fracs = [_mid_fraction(X_e2e[:, i], params['tau'][i], 10.0) for i in active]
    check("e2e", "default end-to-end run: every active detector's gate is genuinely graded (>=15% mid)",
          all(m >= 0.15 for m in mid_fracs),
          f"mid_fracs={[round(m, 3) for m in mid_fracs]}")

    # bound_tau=False ablation still decodes structurally (no bound).
    params_unbound, *_ = optimize_ensemble(
        X_e2e, y_e2e, X_e2e.shape[1], config='threshold', fitness='ap',
        maxiter=50, seed=5, bound_tau=False,
    )
    check("e2e", "bound_tau=False ablation still returns a usable tau vector",
          'tau' in params_unbound and len(params_unbound['tau']) == X_e2e.shape[1])


def main():
    test_tau_bound_math()
    test_gate_saturation_regression()
    test_decode_behavior()
    test_tau_sigma_ratio()
    test_continuous_flag()
    test_end_to_end_gate_health()

    print(f"\n{'─' * 72}")
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} CHECK(S) FAILED:")
        for f in _FAILURES:
            print(f"   - {f}")
        sys.exit(1)
    print("✅ ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
