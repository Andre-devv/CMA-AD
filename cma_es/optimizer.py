"""Generic CMA-ES driver over an (encoding, combinator, fitness) triple.

This is the pure numerical core -- it takes score matrices, not datasets --
so any configuration can be exercised in isolation (see sanity_check_cmaes.py).
"""
import cma
import numpy as np

from cma_es.combinators import PolynomialCombinator
from cma_es.config import make_config
from cma_es.encodings import (
    InteractionOnlyEncoding,
    PolynomialEncoding,
)
from cma_es.fitness import make_fitness, l1_penalty


def _pooled_scores(S_train):
    """Single (N, M) matrix for make_config's tau-init median, whether
    S_train is a plain array or a list of (S_i, y_i) per-copy pairs."""
    if isinstance(S_train, list):
        return np.concatenate([S for S, _ in S_train], axis=0)
    return S_train


def _aggregate(vals, how):
    if how == 'min':
        return min(vals)
    if how == 'mean':
        return sum(vals) / len(vals)
    raise ValueError(f"multi_copy_agg must be 'min' or 'mean', got {how!r}")


def _run_cma(
    encoding, combinator, S_train, y_train, fitness,
    fit_beta=10.0, fit_eta=0.5, fit_margin=0.05, fit_max_pairs=1_000_000,
    fit_buffer=None, fit_max_breakpoints=200, fit_vus_stride=1, l1_lambda=0.0,
    sigma0=None, maxiter=200, popsize=None, seed=42,
    multi_copy_agg='min',
    multi_copy_sample_size=None,
    S_val=None, y_val=None, val_check_every=5,
    x0=None,
    copy_modes=None,
    telemetry=None,
):
    """Core ask/tell CMA-ES loop over one already-built (encoding,
    combinator) pair.

    If S_train is a list of (S_i, y_i) pairs (multi-copy mode, see
    train_injection.inject_train_proxy_anomaly_copies), y_train is ignored
    and each candidate's fitness is multi_copy_agg-aggregated across pairs.

    Parameters
    ----------
    multi_copy_agg : {'min', 'mean'} -- worst-case vs. average fitness across
        copies. Default 'min'.
    multi_copy_sample_size : int, optional -- if smaller than the pool, each
        generation draws a fresh random subset instead of the whole pool.
    S_val, y_val : optional -- held-out validation-fold score/labels for
        checkpointing every val_check_every generations; best-on-val
        candidate returned instead of train-best if any was recorded.
        Metadata stashed on ``es.val_checkpoint``.
    x0 : array_like, optional -- overrides encoding.x0() as the CMA-ES
        initial mean (e.g. a warm start instead of the encoding's own
        uninformed default). Must match
        encoding.dim. None (default) uses encoding.x0() unchanged.
    copy_modes : list[str], optional -- multi_copy only: injection mode label
        per entry of S_train (same order/length), e.g. from
        inject_train_proxy_anomaly_copies' info['copy_mode']. When given,
        the final chosen candidate's per-copy fitness (scored against every
        copy in S_train, not just the last resampled subset) is stashed on
        ``es.final_copy_diagnostics`` as a list of (mode, fitness) pairs --
        diagnoses whether multi_copy_agg='min' is being dominated by one
        injection mode. None (default) skips this.
    """
    fitness_fn = make_fitness(
        fitness, beta=fit_beta, eta=fit_eta,
        margin=fit_margin, max_pairs=fit_max_pairs, buffer=fit_buffer,
        max_breakpoints=fit_max_breakpoints, vus_stride=fit_vus_stride,
    )
    if telemetry is not None:
        telemetry.encoding = encoding   # bind to the encoding actually built

    eval_count = [0]
    multi_copy = isinstance(S_train, list)
    # Independent RNG so pool resampling never perturbs pycma's own sampling
    # sequence (bit-reproducibility preserved for a given seed).
    pool_rng = np.random.RandomState(seed) if multi_copy else None
    resample_pool = (
        multi_copy and multi_copy_sample_size is not None
        and multi_copy_sample_size < len(S_train)
    )
    state = {'active_pool': S_train}

    def objective(x):
        # CMA-ES minimises, so return the negated fitness. Fit on train only.
        params = encoding.decode(np.asarray(x))
        if multi_copy:
            vals = [
                fitness_fn(combinator.combine(S_i, params), y_i)
                for S_i, y_i in state['active_pool']
            ]
            val = _aggregate(vals, multi_copy_agg)
        else:
            s_hat = combinator.combine(S_train, params)
            val = fitness_fn(s_hat, y_train)
        if l1_lambda > 0.0:
            val -= l1_lambda * l1_penalty(params)       # orthogonal L1 modifier
        eval_count[0] += 1
        return -float(val)

    s0 = encoding.sigma0 if sigma0 is None else sigma0
    opts = {'maxiter': maxiter, 'seed': seed, 'verbose': -9}  # verbose -9 silences pycma
    opts.update(encoding.cma_opts)
    if popsize is not None:
        opts['popsize'] = popsize

    val_checkpoint_active = S_val is not None and y_val is not None
    best_val_score = -np.inf
    best_val_params = None
    best_val_generation = None

    x0_vec = encoding.x0() if x0 is None else np.asarray(x0, dtype=np.float64)
    es = cma.CMAEvolutionStrategy(x0_vec, s0, opts)
    while not es.stop():
        if resample_pool:
            idx = pool_rng.choice(len(S_train), size=multi_copy_sample_size, replace=False)
            state['active_pool'] = [S_train[i] for i in idx]
        X = es.ask()
        neg_vals = [objective(x) for x in X]
        es.tell(X, neg_vals)
        if telemetry is not None:
            telemetry.record_generation(es, [-v for v in neg_vals], X)

        if val_checkpoint_active and (es.countiter == 1 or es.countiter % val_check_every == 0):
            candidate = encoding.decode(np.asarray(es.result.xbest))
            val_score = fitness_fn(combinator.combine(S_val, candidate), y_val)
            if l1_lambda > 0.0:
                val_score -= l1_lambda * l1_penalty(candidate)
            if val_score > best_val_score:
                best_val_score = val_score
                best_val_params = candidate
                best_val_generation = int(es.countiter)

    train_best_params = encoding.decode(np.asarray(es.result.xbest))
    if val_checkpoint_active and best_val_params is not None:
        best_params = best_val_params
        es.val_checkpoint = {'generation': best_val_generation, 'score': best_val_score}
    else:
        best_params = train_best_params
        es.val_checkpoint = None

    es.final_copy_diagnostics = None
    if multi_copy and copy_modes is not None:
        final_fit = [
            float(fitness_fn(combinator.combine(S_i, best_params), y_i))
            for S_i, y_i in S_train  # full original pool, not a resampled subset
        ]
        es.final_copy_diagnostics = list(zip(copy_modes, final_fit))

    if telemetry is not None:
        telemetry.finalize(es, best_params)
    return best_params, es, eval_count[0]


def optimize_ensemble(
    S_train, y_train, M,
    config='linear', fitness='pr_auc',
    k=None, gate_beta=10.0,
    fit_beta=10.0, fit_eta=0.5, fit_margin=0.05, fit_max_pairs=1_000_000,
    fit_buffer=None, fit_max_breakpoints=200, fit_vus_stride=1, l1_lambda=0.0,
    sigma0=None, maxiter=200, popsize=None, seed=42,
    full_covariance=True,
    max_weight_share=None,
    bound_tau=True,
    tau_sigma_ratio=1.0,
    tau_bound_scores=None,
    tau_bound_percentile=(15.0, 85.0),
    continuous=True,
    multi_copy_agg='min',
    multi_copy_sample_size=None,
    S_val=None, y_val=None, val_check_every=5,
    x0=None,
    copy_modes=None,
    telemetry=None,
):
    """Optimise an ensemble configuration with CMA-ES. Objective:
    f(x) = A(x) - l1_lambda * ||W_int||_1 (see fitness.l1_penalty for scope).
    Same parameter set as cmaes_ensemble.

    Parameters
    ----------
    fitness : {'f1', 'sigmoid_f1', 'profiled_sigmoid_f1', 'ap', 'pr_auc', 'range_pr_auc', 'vus_pr'}
        Training objective; default 'pr_auc' (exact PR-AUC, the thesis default).
    fit_beta, fit_eta : sigmoid-F1 slope/operating point (fitness='sigmoid_f1' only).
    fit_margin, fit_max_pairs : AP-surrogate margin / pair-count cost gate (fitness='ap').
    fit_buffer : int, optional -- fixed buffer ('range_pr_auc') or max buffer swept ('vus_pr').
    fit_max_breakpoints : int -- breakpoint cost gate (fitness='profiled_sigmoid_f1').
    l1_lambda : float -- L1 modifier strength; 0 disables it. Essential for config='polynomial'.
    full_covariance : bool -- config='polynomial' only: full vs sep-CMA-ES.
    bound_tau : bool -- config='threshold' only: see make_config.
    tau_sigma_ratio : float -- config='threshold', bound_tau=True only: see make_config.
    tau_bound_scores : optional -- config='threshold', bound_tau=True only: see make_config.
    tau_bound_percentile : optional -- config='threshold', bound_tau=True only: see make_config.
    continuous : bool -- configs A/B only: see make_config.
    S_val, y_val, val_check_every : optional -- val-fold checkpointing, see _run_cma.
    x0 : array_like, optional -- overrides encoding.x0() as the CMA-ES initial mean, see
        _run_cma. None (default) uses the encoding's own start.
    copy_modes : list[str], optional -- multi_copy only, see _run_cma. None (default) skips
        the per-mode diagnostic.
    telemetry : TelemetryRecorder, optional -- records the full search history if given;
        must be constructed with the same encoding this run uses.

    Returns
    -------
    (params, encoding, combinator, es, n_evals)
        params     : decoded best parameter dict (contains 'w', maybe 'tau'/'W_int')
        encoding   : the Encoding instance used
        combinator : the Combinator instance used
        es         : the CMAEvolutionStrategy object (for .result.stop etc.)
        n_evals    : number of fitness evaluations performed

    Uses an explicit ask/tell loop (equivalent to es.optimize) so
    per-generation telemetry can be recorded without altering the sampling
    sequence; seeded runs stay bit-reproducible.
    """
    encoding, combinator = make_config(config, M, train_scores=_pooled_scores(S_train), k=k,
                                        gate_beta=gate_beta, full_covariance=full_covariance,
                                        max_weight_share=max_weight_share, bound_tau=bound_tau,
                                        tau_sigma_ratio=tau_sigma_ratio,
                                        tau_bound_scores=tau_bound_scores,
                                        tau_bound_percentile=tau_bound_percentile,
                                        continuous=continuous)

    best_params, es, n_evals = _run_cma(
        encoding, combinator, S_train, y_train, fitness,
        fit_beta=fit_beta, fit_eta=fit_eta, fit_margin=fit_margin,
        fit_max_pairs=fit_max_pairs, fit_buffer=fit_buffer,
        fit_max_breakpoints=fit_max_breakpoints, fit_vus_stride=fit_vus_stride,
        l1_lambda=l1_lambda,
        sigma0=sigma0, maxiter=maxiter, popsize=popsize, seed=seed,
        multi_copy_agg=multi_copy_agg, multi_copy_sample_size=multi_copy_sample_size,
        S_val=S_val, y_val=y_val, val_check_every=val_check_every,
        x0=x0,
        copy_modes=copy_modes,
        telemetry=telemetry,
    )
    return best_params, encoding, combinator, es, n_evals


def optimize_ensemble_staged(
    S_train, y_train, M,
    fitness='pr_auc',
    k=None,
    fit_beta=10.0, fit_eta=0.5, fit_margin=0.05, fit_max_pairs=1_000_000,
    fit_buffer=None, fit_max_breakpoints=200, fit_vus_stride=1, l1_lambda=0.0,
    w_sigma0=None, w_maxiter=200, w_popsize=None,
    int_sigma0=None, int_maxiter=400, int_popsize=None,
    seed=42, full_covariance=True,
    max_weight_share=None,
    multi_copy_agg='min',
    multi_copy_sample_size=None,
    S_val=None, y_val=None, val_check_every=5,
    telemetry=None,
):
    """Block-coordinate fit for the polynomial configuration (Config C):
    weight block and interaction block as two SEPARATE CMA-ES searches,
    closing the step-size coupling a joint search has via CMA-ES's shared
    sigma.

    Stage 1: plain linear-style CMA-ES over the M-dim weight block alone
    (own w_* hyperparameter budget), continuous decode; result frozen as
    w*. Stage 2: w fixed at w*, only the C(M,2)-dim
    interaction block is searched (InteractionOnlyEncoding), L1 as the only
    competing signal. Parameters mirror optimize_ensemble, split into a w_*
    group (stage 1) and int_* group (stage 2; keeps PolynomialEncoding's
    defaults sigma0=0.3, maxiter=400).

    max_weight_share : float, optional -- stage 1 only: cap on one detector's
        weight share (see encodings._cap_weight_share). Continuous decode has
        no floor once a detector is selected into the top-k, so without a cap
        CMA-ES can collapse nearly all weight onto one detector. Default None.
    S_val, y_val, val_check_every : optional -- stage 2 only: held-out
        validation checkpointing (see _run_cma). Picks the generation whose
        interaction block scores best on val instead of train-best, so a
        coefficient set that only looks good by fitting train-fold noise
        loses to an earlier, tamer generation instead of being returned.

    Returns
    -------
    (params, encoding, combinator, es, n_evals) -- same 5-tuple shape as
    optimize_ensemble. encoding is a full PolynomialEncoding for its
    dim/k/pairs/n_pairs metadata only (stage 1 used LinearEncoding, stage 2
    InteractionOnlyEncoding). es is stage 2's CMAEvolutionStrategy (its
    .val_checkpoint attribute is set if S_val/y_val were given).
    n_evals sums both stages. telemetry, if given, records stage 2 only.
    """
    # l1_lambda never passed to stage 1 -- the L1 modifier has no weight-block
    # scope (l1_penalty only reads W_int).
    linear_encoding, linear_combinator = make_config(
        'linear', M, train_scores=_pooled_scores(S_train), k=k,
        max_weight_share=max_weight_share)
    linear_encoding.continuous = True  # explicit regardless of LinearEncoding's own default
    w_params, _w_es, w_evals = _run_cma(
        linear_encoding, linear_combinator, S_train, y_train, fitness,
        fit_beta=fit_beta, fit_eta=fit_eta, fit_margin=fit_margin,
        fit_max_pairs=fit_max_pairs, fit_buffer=fit_buffer,
        fit_max_breakpoints=fit_max_breakpoints, fit_vus_stride=fit_vus_stride,
        l1_lambda=0.0,
        sigma0=w_sigma0, maxiter=w_maxiter, popsize=w_popsize, seed=seed,
        multi_copy_agg=multi_copy_agg, multi_copy_sample_size=multi_copy_sample_size,
        telemetry=None,
    )
    w_star = w_params['w']

    # Stage 2: interaction block only, w frozen at w*.
    poly_encoding = PolynomialEncoding(M, linear_encoding.k, full_covariance=full_covariance)
    combinator = PolynomialCombinator(poly_encoding.pairs)
    int_encoding = InteractionOnlyEncoding(
        M, linear_encoding.k, poly_encoding.pairs, w_star,
        full_covariance=full_covariance,
    )
    int_params, int_es, int_evals = _run_cma(
        int_encoding, combinator, S_train, y_train, fitness,
        fit_beta=fit_beta, fit_eta=fit_eta, fit_margin=fit_margin,
        fit_max_pairs=fit_max_pairs, fit_buffer=fit_buffer,
        fit_max_breakpoints=fit_max_breakpoints, fit_vus_stride=fit_vus_stride,
        l1_lambda=l1_lambda,
        sigma0=int_sigma0, maxiter=int_maxiter, popsize=int_popsize, seed=seed,
        multi_copy_agg=multi_copy_agg, multi_copy_sample_size=multi_copy_sample_size,
        S_val=S_val, y_val=y_val, val_check_every=val_check_every,
        telemetry=telemetry,
    )

    best_params = {'w': w_star, 'W_int': int_params['W_int']}
    return best_params, poly_encoding, combinator, int_es, w_evals + int_evals
