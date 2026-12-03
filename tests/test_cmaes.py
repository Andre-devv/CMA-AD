"""Test runner for the layered CMA-ES ensemble.

Covers every layer in isolation and end-to-end, without datasets or trained
models: everything runs on synthetic score matrices, so a failure points to
the CMA-ES core rather than the data pipeline.

    1. Layer 1 — ExplicitGES decoding invariants
    2. Layer 2 — combinator forward passes vs. hand-computed formulas
    3. Layer 3 — fitness-function properties
    4. Orthogonal L1 modifier — scope and end-to-end shrinkage
    5. End-to-end — all 3 configs x all 4 fitness objectives recover a
       planted perfect detector; seeded runs are reproducible

Run (from the repo root):  python -m tests.test_cmaes            (exit code 0 iff all checks pass)
                            python -m tests.test_cmaes --fast     (skip the full end-to-end matrix)

Config B's (threshold) gate mechanism has its own dedicated test files:
tests/test_threshold_gate.py (numerical core) and
tests/test_threshold_pipeline.py (cmaes_ensemble plumbing).
"""
import sys
import time

import numpy as np
from scipy.special import expit

from cma_es import (
    explicit_ges,
    explicit_ges_continuous,
    LinearEncoding,
    LinearCombinator,
    SoftThresholdCombinator,
    PolynomialCombinator,
    f1_fitness,
    sigmoid_f1_fitness,
    profiled_sigmoid_f1_fitness,
    ap_surrogate_fitness,
    range_pr_auc_fitness,
    vus_pr_fitness,
    l1_penalty,
    make_fitness,
    make_config,
    optimize_ensemble,
    optimize_ensemble_staged,
    TelemetryRecorder,
    dimension_names,
)
from cma_es.fitness import _threshold_search_f1
from cma_es.telemetry import _fitness_diversity

_FAILURES = []


def check(section, name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        _FAILURES.append(f"{section}: {name} {detail}")


def section(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


# ---------------------------------------------------------------------------
# Shared synthetic problem: one perfect detector among noise (as in the
# sanity check), used by the fitness and end-to-end sections.
# ---------------------------------------------------------------------------

def make_problem(seed=0, N=500, M=6, perfect_idx=2):
    rng = np.random.default_rng(seed)
    y = (rng.random(N) < 0.12).astype(int)
    X = rng.random((N, M)).astype(np.float32)
    X[:, perfect_idx] = y.astype(np.float32)
    return X, y, perfect_idx


# ---------------------------------------------------------------------------
# 1. Layer 1 — ExplicitGES invariants
# ---------------------------------------------------------------------------

def test_explicit_ges():
    section("Layer 1 — ExplicitGES decoding invariants")
    rng = np.random.default_rng(1)
    M, k = 8, 4

    for trial in range(200):
        w = explicit_ges(rng.normal(size=M), k)
        assert np.all(w >= 0.0) and abs(w.sum() - 1.0) < 1e-9, "simplex violated"
        assert np.count_nonzero(w) <= k, "support exceeds target ensemble size k"
        # Pseudo-discreteness: every weight is an integer multiple of 1/k
        # (or the vector is a fallback one-hot / uniform).
        mult = w * k
        assert np.allclose(mult, np.round(mult), atol=1e-9), "not pseudo-discrete"
    check("ges", "simplex + support<=k + pseudo-discrete over 200 random vectors", True)

    # Concentration: a strongly dominant raw dimension takes all the mass.
    x = np.zeros(M)
    x[3] = 10.0
    w = explicit_ges(x, k)
    check("ges", "dominant raw dim -> one-hot weight", w[3] == 1.0, f"w={np.round(w, 3)}")

    # A uniform raw vector decodes to a uniform average over k detectors
    # (rank-based trim, documented deviation from the thesis's 1/k cut-off).
    w = explicit_ges(np.zeros(M), k)
    check(
        "ges", "uniform raw vector -> uniform weights over k detectors",
        np.count_nonzero(w) == k and np.allclose(w[w > 0], 1.0 / k),
        f"w={np.round(w, 3)}",
    )

    # k = M keeps a uniform vector alive -> uniform weights.
    w = explicit_ges(np.zeros(M), M)
    check("ges", "k=M keeps the uniform distribution", np.allclose(w, 1.0 / M))

    # Candidates sampled around x0 = 0 must often decode to multi-detector
    # ensembles: the rank-based trim keeps support sizes 1..k reachable.
    Mb, kb = 11, 6
    supports = np.array([
        np.count_nonzero(explicit_ges(rng.normal(0.0, 0.5, Mb), kb))
        for _ in range(2000)
    ])
    check(
        "ges", "sampling around x0: multi-detector supports are the norm",
        supports.mean() > 2.5 and supports.max() == kb
        and np.mean(supports == 1) < 0.2,
        f"mean support={supports.mean():.2f}, max={supports.max()}, "
        f"one-hot rate={np.mean(supports == 1):.3f}",
    )


def test_explicit_ges_continuous():
    section("Layer 1 — continuous ExplicitGES decoding (PolynomialEncoding)")
    rng = np.random.default_rng(1)
    M, k = 8, 4

    for trial in range(200):
        w = explicit_ges_continuous(rng.normal(size=M), k)
        assert np.all(w >= 0.0) and abs(w.sum() - 1.0) < 1e-9, "simplex violated"
        assert np.count_nonzero(w) <= k, "support exceeds target ensemble size k"
    check("ges-cont", "simplex + support<=k over 200 random vectors", True)

    # A dominant raw dimension still takes (almost) all the mass -- softmax
    # never reaches exactly 1.0, unlike the discrete decode's one-hot.
    x = np.zeros(M)
    x[3] = 10.0
    w = explicit_ges_continuous(x, k)
    check("ges-cont", "dominant raw dim -> weight close to 1",
          w[3] > 0.999 and w[3] < 1.0, f"w={np.round(w, 6)}")

    # A moderately differentiated raw vector must not decode to an exact uniform
    # tie under the continuous decode (the discrete decode gives 1/k each).
    Mb, kb = 12, 6
    x_moderate = np.array([0.35, 0.26, -0.52, -0.12, 0.29, -0.06,
                            0.29, 0.12, -0.10, -0.13, 0.38, -0.35])
    w_discrete = explicit_ges(x_moderate, kb)
    w_continuous = explicit_ges_continuous(x_moderate, kb)
    check(
        "ges-cont", "moderate differentiation survives continuous decode "
        "where the discrete decode rounds it away to a uniform tie",
        np.allclose(w_discrete[w_discrete > 0], 1.0 / kb)
        and np.std(w_continuous[w_continuous > 0]) > 1e-3,
        f"discrete={np.round(w_discrete, 4)} continuous={np.round(w_continuous, 4)}",
    )

    # k = M keeps a uniform vector alive -> uniform weights (same as discrete).
    w = explicit_ges_continuous(np.zeros(M), M)
    check("ges-cont", "k=M keeps the uniform distribution", np.allclose(w, 1.0 / M))

    # max_share must hold even when k-1 of the k selected detectors underflow
    # to 0.0 before capping.
    Mb, kb = 12, 6
    x_peaked = np.zeros(Mb)
    x_peaked[8] = 30.0
    w_capped = explicit_ges_continuous(x_peaked, kb, max_share=0.35)
    check("ges-cont", "max_share holds under a numerically-collapsed softmax",
          w_capped.max() <= 0.35 + 1e-9, f"w={np.round(w_capped, 4)}")
    check("ges-cont", "excess redistributes across the other selected detectors, not just index 8",
          np.count_nonzero(w_capped) == kb, f"support={np.count_nonzero(w_capped)}")


# ---------------------------------------------------------------------------
# 2. Layer 2 — combinators vs. hand-computed formulas
# ---------------------------------------------------------------------------

def test_combinators():
    section("Layer 2 — combinator forward passes")
    rng = np.random.default_rng(2)
    N, M = 64, 5
    S = rng.random((N, M))
    w = rng.dirichlet(np.ones(M))

    # linear
    got = LinearCombinator().combine(S, {'w': w})
    want = sum(w[i] * S[:, i] for i in range(M))
    check("comb", "linear == sum_i w_i s_i", np.allclose(got, want))

    # soft-threshold gate
    tau = rng.random(M)
    beta = 7.5
    got = SoftThresholdCombinator(beta=beta).combine(S, {'w': w, 'tau': tau})
    want = sum(w[i] * S[:, i] * expit(beta * (S[:, i] - tau[i])) for i in range(M))
    check("comb", "soft-threshold == sum_i w_i s_i sigma(beta(s_i - tau_i))",
          np.allclose(got, want))

    # Gate limits: beta -> inf recovers a hard gate; s >> tau passes through.
    hard = SoftThresholdCombinator(beta=1e6).combine(S, {'w': w, 'tau': tau})
    want_hard = sum(w[i] * S[:, i] * (S[:, i] > tau[i]) for i in range(M))
    check("comb", "beta->inf recovers the hard threshold",
          np.allclose(hard, want_hard, atol=1e-6))

    # Polynomial interactions vs. an explicit double loop. The interaction sum
    # is tanh-bounded to (-1, 1) before it is added to the linear term.
    pairs = [(i, j) for i in range(M) for j in range(i + 1, M)]
    W_int = rng.normal(size=len(pairs))
    comb = PolynomialCombinator(pairs)
    got = comb.combine(S, {'w': w, 'W_int': W_int})
    raw_interaction = sum(
        W_int[p] * S[:, i] * S[:, j] for p, (i, j) in enumerate(pairs)
    )
    want = S @ w + np.tanh(raw_interaction)
    check("comb", "polynomial == linear + tanh(sum_{i<j} w_ij s_i s_j)",
          np.allclose(got, want))

    # Cache correctness: same matrix object reuses products; a DIFFERENT
    # matrix of identical shape must not collide with the cache.
    S2 = rng.random((N, M))
    got2 = comb.combine(S2, {'w': w, 'W_int': W_int})
    raw_interaction2 = sum(
        W_int[p] * S2[:, i] * S2[:, j] for p, (i, j) in enumerate(pairs)
    )
    want2 = S2 @ w + np.tanh(raw_interaction2)
    check("comb", "pair-product cache does not alias a same-shape matrix",
          np.allclose(got2, want2))

    # Zero interactions reduce polynomial to linear.
    got0 = comb.combine(S, {'w': w, 'W_int': np.zeros(len(pairs))})
    check("comb", "W_int=0 reduces polynomial to linear", np.allclose(got0, S @ w))

    # An out-of-range test score must not blow up the interaction term: pair
    # products use S clipped to [0, 1], the linear term the raw S.
    S_wild = S.copy()
    S_wild[0, :] = 8.0  # one row far outside the [0, 1] training range
    comb_fresh = PolynomialCombinator(pairs)  # fresh cache, avoid aliasing S
    got_wild = comb_fresh.combine(S_wild, {'w': w, 'W_int': W_int})
    S_clipped = np.clip(S_wild, 0.0, 1.0)
    raw_interaction_clipped = sum(
        W_int[p] * S_clipped[:, i] * S_clipped[:, j] for p, (i, j) in enumerate(pairs)
    )
    want_wild = S_wild @ w + np.tanh(raw_interaction_clipped)  # linear term stays unclipped
    check("comb", "out-of-range scores are clipped before the pairwise product, not the linear term",
          np.allclose(got_wild, want_wild))


# ---------------------------------------------------------------------------
# 3. Layer 3 — fitness functions
# ---------------------------------------------------------------------------

def test_fitness():
    section("Layer 3 — fitness functions")
    rng = np.random.default_rng(3)
    N = 400
    y = (rng.random(N) < 0.15).astype(int)
    perfect = y.astype(float)                       # scores == labels
    random_scores = rng.random(N)
    inverted = 1.0 - perfect

    # --- thresholded F1 baseline
    check("fit", "f1: perfect separation -> 1.0",
          f1_fitness(perfect, y) > 0.999, f"{f1_fitness(perfect, y):.4f}")
    check("fit", "f1: perfect > random",
          f1_fitness(perfect, y) > f1_fitness(random_scores, y))

    # --- Sigmoid-F1
    soft = sigmoid_f1_fitness(perfect, y, beta=10.0, eta=0.5)
    hard_limit = sigmoid_f1_fitness(perfect, y, beta=1e5, eta=0.5)
    check("fit", "sigmoid_f1: beta->inf recovers hard F1 on separated scores",
          abs(hard_limit - 1.0) < 1e-3, f"{hard_limit:.5f}")
    check("fit", "sigmoid_f1: smooth value in (0, 1]", 0.0 < soft <= 1.0, f"{soft:.4f}")
    check("fit", "sigmoid_f1: perfect > random",
          sigmoid_f1_fitness(perfect, y) > sigmoid_f1_fitness(random_scores, y))

    # --- profiled Sigmoid-F1 (eta profiled out exactly per evaluation
    # instead of fixed or CMA-ES-adapted)
    check("fit", "profiled_sigmoid_f1: perfect separation -> near the beta=10 saturation ceiling",
          profiled_sigmoid_f1_fitness(perfect, y, beta=10.0) > 0.95,
          f"{profiled_sigmoid_f1_fitness(perfect, y, beta=10.0):.4f}")
    check("fit", "profiled_sigmoid_f1: never worse than a badly-placed fixed eta on the same scores",
          profiled_sigmoid_f1_fitness(perfect, y, beta=10.0)
          >= sigmoid_f1_fitness(perfect, y, beta=10.0, eta=0.95) - 1e-9)
    check("fit", "profiled_sigmoid_f1: deterministic across repeated calls (fixed-seed subsampling)",
          profiled_sigmoid_f1_fitness(random_scores, y, beta=10.0, max_breakpoints=20)
          == profiled_sigmoid_f1_fitness(random_scores, y, beta=10.0, max_breakpoints=20))
    check("fit", "profiled_sigmoid_f1: subsampled estimator stays close to the full breakpoint sweep",
          abs(profiled_sigmoid_f1_fitness(random_scores, y, beta=10.0, max_breakpoints=20)
              - profiled_sigmoid_f1_fitness(random_scores, y, beta=10.0, max_breakpoints=10**9)) < 0.1)
    # Anomalies at 1.0, normals in [0, 0.9]: a fixed eta = 0.5 misjudges these
    # scores, the profiled version should not.
    rng2 = np.random.default_rng(7)
    y_skew = (rng2.random(600) < 0.05).astype(int)
    s_skew = np.where(y_skew == 1, 1.0, rng2.random(600) * 0.9)
    fixed_bad = sigmoid_f1_fitness(s_skew, y_skew, beta=10.0, eta=0.5)
    profiled_val = profiled_sigmoid_f1_fitness(s_skew, y_skew, beta=10.0)
    check("fit", "profiled_sigmoid_f1: closes most of the gap a badly-placed fixed eta leaves",
          profiled_val > fixed_bad + 0.1,
          f"fixed(eta=0.5)={fixed_bad:.3f} profiled={profiled_val:.3f}")

    # --- AP surrogate (pairwise squared hinge)
    check("fit", "ap: separation beyond margin attains the maximum 0",
          ap_surrogate_fitness(perfect, y, margin=0.05) == 0.0)
    check("fit", "ap: perfect > random > inverted ordering",
          ap_surrogate_fitness(perfect, y)
          > ap_surrogate_fitness(random_scores, y)
          > ap_surrogate_fitness(inverted, y))
    # Fixed-seed subsample must be deterministic and close to the exact loss.
    exact = ap_surrogate_fitness(random_scores, y, max_pairs=10**9)
    sub1 = ap_surrogate_fitness(random_scores, y, max_pairs=2000)
    sub2 = ap_surrogate_fitness(random_scores, y, max_pairs=2000)
    check("fit", "ap: subsampled estimator is deterministic", sub1 == sub2)
    check("fit", "ap: subsampled estimator tracks the exact loss",
          abs(sub1 - exact) < 0.05, f"exact={exact:.4f} sub={sub1:.4f}")

    # --- range-AUC-PR at a fixed buffer (train-cheap)
    rp_perfect = range_pr_auc_fitness(perfect, y, buffer=5)
    rp_random = range_pr_auc_fitness(random_scores, y, buffer=5)
    check("fit", "range_pr_auc: perfect > random",
          rp_perfect > rp_random, f"{rp_perfect:.4f} vs {rp_random:.4f}")
    # Note: RangeAUC's recall denominator averages the original and buffer-
    # extended positive counts (P_new = (P + sum(extended))/2 in the VUS
    # implementation), so point predictions cannot reach recall 1 under label
    # extension — the attainable ceiling here is ~0.85, not 1.0.
    check("fit", "range_pr_auc: perfect scores near the attainable ceiling",
          rp_perfect > 0.8, f"{rp_perfect:.4f}")
    check("fit", "range_pr_auc: degenerate all-normal labels -> 0.0",
          range_pr_auc_fitness(random_scores, np.zeros(N, dtype=int)) == 0.0)

    # --- full VUS-PR opted in as a training objective (expensive opt-in --
    # small buffer/N here to keep the O(N*buffer) sweep cheap in tests)
    vp_perfect = vus_pr_fitness(perfect, y, buffer=5)
    vp_random = vus_pr_fitness(random_scores, y, buffer=5)
    check("fit", "vus_pr: perfect > random",
          vp_perfect > vp_random, f"{vp_perfect:.4f} vs {vp_random:.4f}")
    check("fit", "vus_pr: perfect scores score highly",
          vp_perfect > 0.8, f"{vp_perfect:.4f}")
    check("fit", "vus_pr: degenerate all-normal labels -> 0.0",
          vus_pr_fitness(random_scores, np.zeros(N, dtype=int)) == 0.0)

    # --- vus_pr stride: stride=1 must equal omitting it.
    buf = 20
    vp_dense_explicit = vus_pr_fitness(perfect, y, buffer=buf, stride=1)
    vp_dense_default = vus_pr_fitness(perfect, y, buffer=buf)
    check("fit", "vus_pr: stride=1 is identical to the (default) dense sweep",
          vp_dense_explicit == vp_dense_default,
          f"{vp_dense_explicit:.6f} vs {vp_dense_default:.6f}")

    vp_strided = vus_pr_fitness(perfect, y, buffer=buf, stride=5)
    check("fit", "vus_pr: strided sweep is finite and stays in the same ballpark as dense",
          np.isfinite(vp_strided) and abs(vp_strided - vp_dense_default) < 0.3,
          f"dense={vp_dense_default:.4f} stride5={vp_strided:.4f}")
    check("fit", "vus_pr: strided sweep still ranks perfect > random",
          vp_strided > vus_pr_fitness(random_scores, y, buffer=buf, stride=5))

    # --- make_fitness dispatch
    for name in ('f1', 'sigmoid_f1', 'ap', 'range_pr_auc', 'vus_pr'):
        fn = make_fitness(name, buffer=5)
        val = fn(perfect, y)
        check("fit", f"make_fitness('{name}') returns a finite scalar",
              np.isfinite(val), f"{val:.4f}")
    fn_strided = make_fitness('vus_pr', buffer=buf, vus_stride=5)
    check("fit", "make_fitness('vus_pr', vus_stride=...) threads the stride through",
          fn_strided(perfect, y) == vp_strided)
    try:
        make_fitness('vus_roc')
        ok = False
    except ValueError:
        ok = True
    check("fit", "make_fitness('vus_roc') rejected (not implemented)", ok)
    try:
        make_fitness('nonsense')
        ok = False
    except ValueError:
        ok = True
    check("fit", "make_fitness rejects unknown objectives", ok)


# ---------------------------------------------------------------------------
# 4. The orthogonal L1 modifier
# ---------------------------------------------------------------------------

def test_l1_modifier():
    section("Orthogonal L1 modifier")
    rng = np.random.default_rng(4)

    # Scope: interaction coefficients only; simplex weights and
    # thresholds are excluded by design.
    w = rng.dirichlet(np.ones(5))
    check("l1", "no interaction block -> zero penalty",
          l1_penalty({'w': w}) == 0.0)
    check("l1", "thresholds excluded from the penalty",
          l1_penalty({'w': w, 'tau': rng.normal(size=5)}) == 0.0)
    W_int = np.array([0.5, -1.5, 0.0])
    check("l1", "penalty == ||W_int||_1",
          l1_penalty({'w': w, 'W_int': W_int}) == 2.0)

    # End-to-end shrinkage: on a problem where interactions carry no signal,
    # the L1-regularised polynomial run must end with less interaction mass.
    X, y, _ = make_problem()
    M = X.shape[1]
    common = dict(config='polynomial', fitness='sigmoid_f1', maxiter=60, seed=42)
    params_free, *_ = optimize_ensemble(X, y, M, l1_lambda=0.0, **common)
    params_reg, *_ = optimize_ensemble(X, y, M, l1_lambda=1.0, **common)
    mass_free = float(np.sum(np.abs(params_free['W_int'])))
    mass_reg = float(np.sum(np.abs(params_reg['W_int'])))
    check("l1", "L1 shrinks interaction mass on a no-interaction problem",
          mass_reg < mass_free,
          f"||W_int||_1: {mass_free:.3f} -> {mass_reg:.3f}")


# Config B (threshold) gate-mechanism tests live in their own file --
# tests/test_threshold_gate.py -- not here.


# ---------------------------------------------------------------------------
# 5. End-to-end — full config x fitness matrix + reproducibility
# ---------------------------------------------------------------------------

def test_end_to_end(fast=False):
    section("End-to-end — coupled configs x fitness objectives")
    X, y, perfect_idx = make_problem()
    M = X.shape[1]

    configs = ('linear', 'threshold', 'polynomial')
    objectives = ('f1', 'sigmoid_f1', 'profiled_sigmoid_f1', 'ap', 'range_pr_auc')
    if fast:
        objectives = ('f1', 'sigmoid_f1')

    for config in configs:
        for fitness in objectives:
            # Polynomial gets the (essential) L1 modifier; the range-aware
            # fitness gets a small explicit buffer suited to the synthetic
            # point anomalies (no periodic structure to estimate from).
            kwargs = dict(maxiter=100, seed=42)
            if config == 'polynomial':
                kwargs['l1_lambda'] = 0.5
            if fitness == 'range_pr_auc':
                kwargs['fit_buffer'] = 5

            t0 = time.time()
            params, encoding, combinator, es, n_evals = optimize_ensemble(
                X, y, M, config=config, fitness=fitness, **kwargs
            )
            elapsed = time.time() - t0
            w = params['w']
            s_hat = combinator.combine(X, params)

            # Quality = ranking: fraction of correctly ordered (pos, neg)
            # score pairs. Threshold-free on purpose — the quantile-grid F1
            # sweep can miss the separating gap of a perfectly-ranked
            # solution, under-reporting it as ~0.98.
            pos, neg = s_hat[y == 1], s_hat[y == 0]
            auc = float(np.mean(pos[:, None] > neg[None, :]))

            if config == 'threshold':
                # Config B has two suppression mechanisms: noise detectors
                # can be muted by their tau gate alone, so weight mass on a
                # gated-off detector is a valid optimum. Require the perfect
                # detector active rather than weight-dominant.
                w_ok = w[perfect_idx] > 0.0
            elif config == 'polynomial':
                # The continuous decode rarely gives exact ties, and the interaction block
                # can carry part of the signal, so require the perfect detector to be active
                # (AUC is the quality check).
                w_ok = w[perfect_idx] > 0.0
            else:
                # 'linear': exact n/k ties can occur, so the same check.
                w_ok = w[perfect_idx] > 0.0

            # Polynomial searches M + C(M,2) dims with a diagonal model over
            # the pseudo-discrete plateau landscape; within this smoke-test
            # budget it reliably reaches near-perfect, not exact, ranking.
            min_auc = 0.90 if config == 'polynomial' else 0.999
            ok = w_ok and (auc > min_auc)
            check(
                "e2e", f"{config:<10} x {fitness:<12}", ok,
                f"AUC={auc:.4f} w*={w[perfect_idx]:.2f} "
                f"dim={encoding.dim} evals={n_evals} {elapsed:.1f}s",
            )

    # Reproducibility: identical seeds -> identical solutions.
    p1, *_ = optimize_ensemble(X, y, M, config='linear', fitness='f1',
                               maxiter=50, seed=7)
    p2, *_ = optimize_ensemble(X, y, M, config='linear', fitness='f1',
                               maxiter=50, seed=7)
    check("e2e", "seeded runs are bit-identical",
          np.array_equal(p1['w'], p2['w']))

    # Coupling guard: invalid layer combinations must not build.
    try:
        make_config('nonsense', M)
        ok = False
    except ValueError:
        ok = True
    check("e2e", "unknown configuration rejected", ok)


# ---------------------------------------------------------------------------
# 6. Telemetry — analysis-artefact collection
# ---------------------------------------------------------------------------

def test_telemetry():
    section("Telemetry — analysis artefacts")
    import json
    import tempfile

    X, y, perfect_idx = make_problem()
    M = X.shape[1]

    # --- full-covariance config (A): the covariance IS the key artefact
    rec = TelemetryRecorder(snapshot_every=5)
    params, encoding, _, es, _ = optimize_ensemble(
        X, y, M, config='linear', fitness='sigmoid_f1',
        maxiter=40, seed=42, telemetry=rec,
    )
    G = len(rec.gen)
    arrays = rec.arrays()

    check("tel", "one record per generation",
          G == es.countiter and len(rec.sigma) == G, f"G={G}")
    check("tel", "convergence curve is monotone (best-so-far)",
          bool(np.all(np.diff(arrays['fit_best_so_far']) >= 0)))
    check("tel", "condition number finite and >= 1",
          bool(np.all(np.isfinite(arrays['cond'])) and np.all(arrays['cond'] >= 1.0)),
          f"final={arrays['cond'][-1]:.2f}")
    check("tel", "weight trajectory has shape (G, M) and stays on the simplex",
          arrays['mean_w_history'].shape == (G, M)
          and np.allclose(arrays['mean_w_history'].sum(axis=1), 1.0))
    check("tel", "final C is (M, M) with unit-diagonal correlation",
          arrays['C_final'].shape == (M, M)
          and np.allclose(np.diag(arrays['corr_final']), 1.0))
    check("tel", "eigen-decomposition consistent with C",
          np.allclose(
              arrays['C_eigenvectors'] @ np.diag(arrays['C_eigenvalues'])
              @ arrays['C_eigenvectors'].T,
              arrays['C_final'], atol=1e-8))
    check("tel", "covariance snapshots taken at the configured interval",
          len(rec.C_snapshots) >= 1
          and all(g == 1 or g % 5 == 0 for g, _ in rec.C_snapshots))
    check("tel", "one-hot rate recorded, population not collapsed at the uniform x0",
          len(rec.onehot_rate) == G and rec.onehot_rate[0] < 0.5,
          f"gen1={rec.onehot_rate[0]:.2f}")
    check("tel", "support history bounded by k",
          max(rec.mean_support) <= encoding.k)
    check("tel", "ranking-degeneracy histories recorded, one entry per generation",
          len(rec.n_unique_fitness) == G and len(rec.unique_fitness_ratio) == G
          and len(rec.top_tie_fraction) == G and len(rec.fitness_entropy) == G
          and len(rec.stall_count) == G and len(rec.best_repeat_run) == G)
    check("tel", "unique-fitness ratio and entropy are bounded in (0, 1]",
          all(0.0 < r <= 1.0 for r in rec.unique_fitness_ratio)
          and all(0.0 <= e <= 1.0 for e in rec.fitness_entropy))
    check("tel", "top tie is never larger than the largest tie of the generation",
          all(t <= L for t, L in zip(rec.top_tie_size, rec.largest_tie_size)))
    check("tel", "stall_count resets to 0 whenever fit_best_so_far improves",
          all(rec.stall_count[i] == 0
              for i in range(1, G)
              if arrays['fit_best_so_far'][i] > arrays['fit_best_so_far'][i - 1] + 1e-9))

    names = dimension_names(encoding, [f"det{i}" for i in range(M)])
    check("tel", "dimension names align with search dimensionality",
          len(names) == encoding.dim and names[perfect_idx] == f"w:det{perfect_idx}")

    # round-trip: save -> load
    with tempfile.TemporaryDirectory() as td:
        npz_path, json_path = rec.save(f"{td}/run", extra_summary={'probe': 1})
        loaded = np.load(npz_path)
        with open(json_path) as f:
            summary = json.load(f)
        check("tel", "npz/json round-trip preserves histories",
              np.array_equal(loaded['fit_best_so_far'], arrays['fit_best_so_far'])
              and summary['probe'] == 1 and summary['n_generations'] == G)

    # --- ranking-degeneracy math: unit-test _fitness_diversity
    # directly on hand-built populations, since the *degree* of ties any
    # given CMA-ES run produces depends on the problem instance — the
    # function's correctness does not.
    flat_vals = np.full(20, 0.75)               # total plateau: every candidate tied
    d_flat = _fitness_diversity(flat_vals)
    check("tel", "fully flat population -> 1 unique value, entropy 0, top tie = all",
          d_flat['n_unique'] == 1 and d_flat['entropy_norm'] == 0.0
          and d_flat['top_tie_size'] == 20 and d_flat['largest_tie_size'] == 20)

    distinct_vals = np.linspace(0.0, 1.0, 20)   # no ties at all
    d_distinct = _fitness_diversity(distinct_vals)
    check("tel", "fully distinct population -> n unique values, entropy 1, top tie = 1",
          d_distinct['n_unique'] == 20 and abs(d_distinct['entropy_norm'] - 1.0) < 1e-9
          and d_distinct['top_tie_size'] == 1)

    mixed_vals = np.array([0.9, 0.9, 0.9, 0.5, 0.5, 0.1])  # top-tied plateau + a singleton
    d_mixed = _fitness_diversity(mixed_vals)
    check("tel", "mixed population: rank-1 tie group and largest tie group both sized correctly",
          d_mixed['n_unique'] == 3 and d_mixed['top_tie_size'] == 3
          and d_mixed['largest_tie_size'] == 3,
          f"{d_mixed}")

    # --- diagonal config (C): stds carry the scales, no C matrix exists
    rec_d = TelemetryRecorder(snapshot_every=5)
    _, enc_d, _, es_d, _ = optimize_ensemble(
        X, y, M, config='polynomial', fitness='sigmoid_f1',
        l1_lambda=0.5, maxiter=30, seed=42, telemetry=rec_d,
        full_covariance=False,
    )
    arr_d = rec_d.arrays()
    check("tel", "sep-CMA-ES: per-coordinate stds recorded, no C snapshots",
          arr_d['stds_history'].shape == (len(rec_d.gen), enc_d.dim)
          and len(rec_d.C_snapshots) == 0 and 'C_final' not in arr_d)
    check("tel", "sep-CMA-ES: interaction-mass history recorded",
          len(rec_d.mean_interaction_mass) == len(rec_d.gen)
          and all(m >= 0 for m in rec_d.mean_interaction_mass))

    # telemetry must not perturb the optimisation (identical seeds, with and
    # without a recorder, must give identical solutions)
    p_plain, *_ = optimize_ensemble(X, y, M, config='linear', fitness='f1',
                                    maxiter=30, seed=11)
    p_rec, *_ = optimize_ensemble(X, y, M, config='linear', fitness='f1',
                                  maxiter=30, seed=11,
                                  telemetry=TelemetryRecorder())
    check("tel", "recording does not perturb the optimisation",
          np.array_equal(p_plain['w'], p_rec['w']))


# ---------------------------------------------------------------------------
# 4a. Block-coordinate polynomial fit
# ---------------------------------------------------------------------------

def test_staged_polynomial():
    section("Block-coordinate polynomial fit -- optimize_ensemble_staged")
    X, y, perfect_idx = make_problem()
    M = X.shape[1]

    # Stage 1 reuses LinearEncoding/LinearCombinator with the continuous decode,
    # set explicitly in optimize_ensemble_staged (independent of the default of
    # config='linear').
    w_maxiter, w_seed = 60, 42
    p_linear, enc_linear, *_ = optimize_ensemble(
        X, y, M, config='linear', fitness='sigmoid_f1',
        maxiter=w_maxiter, seed=w_seed,
    )
    check("staged", "standalone config='linear' defaults to continuous weights",
          enc_linear.continuous is True)

    # Check the encoding itself (a full run can legitimately converge to one
    # detector): stage 1 must use continuous=True and differ from the discrete
    # decode on a moderately differentiated vector.
    x_moderate = np.array([0.35, 0.26, -0.52, -0.12, 0.29, -0.06])
    enc_discrete = LinearEncoding(M, 3, continuous=False)
    enc_cont = LinearEncoding(M, 3, continuous=True)
    w_discrete = enc_discrete.decode(x_moderate)['w']
    w_cont = enc_cont.decode(x_moderate)['w']
    check("staged", "LinearEncoding(continuous=True) decodes differently from continuous=False",
          not np.allclose(w_discrete, w_cont),
          f"discrete={np.round(w_discrete, 4)} continuous={np.round(w_cont, 4)}")

    p_staged, encoding, combinator, es, n_evals = optimize_ensemble_staged(
        X, y, M, fitness='sigmoid_f1',
        w_maxiter=w_maxiter, seed=w_seed,
        int_maxiter=60, l1_lambda=0.5,
    )

    # Returned encoding/combinator/shapes match the joint PolynomialEncoding's
    # contract, so cmaes_ensemble can treat this as a drop-in replacement.
    check("staged", "returned encoding dim == M + C(M,2)",
          encoding.dim == M + len(encoding.pairs))
    check("staged", "W_int has one coefficient per pair",
          p_staged['W_int'].shape == (len(encoding.pairs),))
    check("staged", "n_evals sums both stages", n_evals > w_maxiter)

    # Stage 2 must still shrink the interaction mass under l1_lambda.
    p_free, *_ = optimize_ensemble_staged(
        X, y, M, fitness='sigmoid_f1', w_maxiter=w_maxiter, seed=w_seed,
        int_maxiter=60, l1_lambda=0.0,
    )
    p_reg, *_ = optimize_ensemble_staged(
        X, y, M, fitness='sigmoid_f1', w_maxiter=w_maxiter, seed=w_seed,
        int_maxiter=60, l1_lambda=0.5,
    )
    mass_free = float(np.sum(np.abs(p_free['W_int'])))
    mass_reg = float(np.sum(np.abs(p_reg['W_int'])))
    check("staged", "L1 shrinks interaction mass in stage 2, decoupled from the weight block",
          mass_reg < mass_free, f"||W_int||_1: {mass_free:.3f} -> {mass_reg:.3f}")

    # End-to-end quality: the combined ensemble should still recover the
    # planted detector, same bar as the joint search's smoke test.
    s_hat = combinator.combine(X, p_staged)
    pos, neg = s_hat[y == 1], s_hat[y == 0]
    auc = float(np.mean(pos[:, None] > neg[None, :]))
    check("staged", "combined ensemble recovers near-perfect ranking",
          auc > 0.90, f"AUC={auc:.4f}")
    check("staged", "perfect detector carries real weight",
          p_staged['w'][perfect_idx] > 0.0)

    # Telemetry is bound to stage 2 (InteractionOnlyEncoding); the one-hot
    # diagnostic of the weight block must not be computed on interaction terms.
    rec = TelemetryRecorder()
    p_tel, enc_tel, _comb_tel, _es_tel, _n = optimize_ensemble_staged(
        X, y, M, fitness='sigmoid_f1', w_maxiter=30, seed=w_seed,
        int_maxiter=15, l1_lambda=0.1, telemetry=rec,
    )
    check("staged", "telemetry recorder bound to stage 2 (dim == n_pairs)",
          rec.encoding.dim == rec.encoding.n_pairs and rec.encoding.dim != enc_tel.dim)
    check("staged", "onehot_rate is NaN throughout (not applicable to stage 2)",
          len(rec.onehot_rate) > 0 and all(np.isnan(v) for v in rec.onehot_rate))
    check("staged", "mean_w_history is constant across stage 2 (weights frozen from stage 1)",
          np.allclose(np.asarray(rec.mean_w_history), np.asarray(rec.mean_w_history)[0]))

    # max_weight_share: uncapped, stage 1 concentrates on the strongest detector;
    # capped, the weight must spread.
    Xd, yd, strong_idx = make_problem(seed=3, perfect_idx=1)
    p_uncapped, *_ = optimize_ensemble_staged(
        Xd, yd, Xd.shape[1], fitness='sigmoid_f1',
        w_maxiter=w_maxiter, seed=w_seed, int_maxiter=10, l1_lambda=0.0,
    )
    p_capped, *_ = optimize_ensemble_staged(
        Xd, yd, Xd.shape[1], fitness='sigmoid_f1',
        w_maxiter=w_maxiter, seed=w_seed, int_maxiter=10, l1_lambda=0.0,
        max_weight_share=0.35,
    )
    check("staged", "max_weight_share=None lets stage 1 collapse onto the strongest detector",
          p_uncapped['w'].max() > 0.9, f"w={np.round(p_uncapped['w'], 3)}")
    check("staged", "max_weight_share=0.35 caps stage 1's weight collapse",
          p_capped['w'].max() <= 0.35 + 1e-9, f"w={np.round(p_capped['w'], 3)}")

    # val_checkpoint (stage 2 only): None without validation data; with S_val and
    # y_val a checkpoint is recorded.
    X_val, y_val, _ = make_problem(seed=99)
    _p_no_val, _e_no_val, _c_no_val, es_no_val, _n_no_val = optimize_ensemble_staged(
        X, y, M, fitness='sigmoid_f1', w_maxiter=w_maxiter, seed=w_seed,
        int_maxiter=30, l1_lambda=0.0,
    )
    check("staged", "es.val_checkpoint stays None without S_val/y_val",
          es_no_val.val_checkpoint is None)

    _p_val, _e_val, _c_val, es_val, _n_val = optimize_ensemble_staged(
        X, y, M, fitness='sigmoid_f1', w_maxiter=w_maxiter, seed=w_seed,
        int_maxiter=30, l1_lambda=0.0,
        S_val=X_val, y_val=y_val, val_check_every=5,
    )
    vc = es_val.val_checkpoint
    check("staged", "es.val_checkpoint activates for stage 2 when S_val/y_val are given",
          vc is not None and 1 <= vc['generation'] <= 30 and isinstance(vc['score'], float),
          f"val_checkpoint={vc}")


def main():
    fast = '--fast' in sys.argv
    t0 = time.time()
    test_explicit_ges()
    test_explicit_ges_continuous()
    test_combinators()
    test_fitness()
    test_l1_modifier()
    test_telemetry()
    test_staged_polynomial()
    test_end_to_end(fast=fast)

    print(f"\n{'─' * 72}")
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} CHECK(S) FAILED ({time.time() - t0:.1f}s):")
        for f in _FAILURES:
            print(f"   - {f}")
        sys.exit(1)
    print(f"✅ ALL CHECKS PASSED ({time.time() - t0:.1f}s)")


if __name__ == "__main__":
    main()
