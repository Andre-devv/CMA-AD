"""Pipeline-facing driver: ``cmaes_ensemble``.

Integrates the layered CMA-ES optimiser into the RAMSeS model-selection
pipeline. Return tuple mirrors ``genetic_algorithm`` (drop-in replacement
at the ensemble-selection stage).
"""
import os
import time
from copy import deepcopy

import numpy as np
from loguru import logger

from shared.metrics import (
    prauc, get_range_vus_roc, composite_f1_best, composite_f1_at_threshold,
    bias_rank_correlation,
)
from cma_es.threshold_calibration import frozen_threshold_report, select_headline_f1
from ga_rf.ensemble_ga import (
    evaluate_individual_models,
    evaluate_model_consistently,
)
from cma_es.fitness import (
    _threshold_search_f1, _threshold_search_f1_adjusted,
    _minmax, estimate_buffer_length,
)
from cma_es.train_injection import (
    inject_train_proxy_anomalies,
    inject_train_proxy_anomaly_copies,
    inject_train_proxy_anomaly_copies_from_modes,
    GOSWAMI5_MODES,
)
from cma_es.optimizer import (
    optimize_ensemble,
    optimize_ensemble_staged,
)
from cma_es.telemetry import TelemetryRecorder, dimension_names


def cmaes_ensemble(
    dataset, entity,
    train_data, test_data,
    algorithm_list, trained_models,
    val_data=None,
    config='linear',
    fitness='pr_auc',
    k=None,
    gate_beta=10.0,
    fit_beta=10.0,
    fit_eta=0.5,
    fit_margin=0.05,
    fit_max_pairs=1_000_000,
    fit_buffer=None,
    fit_max_breakpoints=200,
    fit_vus_stride=1,
    l1_lambda=0.0,
    sigma0=None,
    maxiter=200,
    popsize=None,
    seed=42,
    full_covariance=True,
    max_weight_share=None,
    bound_tau=True,
    tau_sigma_ratio=1.0,
    tau_bound_extend=False,
    tau_bound_percentile=(15.0, 85.0),
    continuous=True,
    val_checkpoint=False,
    val_check_every=5,
    two_stage=None,
    w_sigma0=None,
    w_maxiter=200,
    w_popsize=None,
    eval_vus=True,
    train_inject_rate_multiplier=1.0,
    train_inject_mode='spike',
    train_inject_multi_copy_agg='mean',
    train_inject_pool_size=8,
    train_inject_pool_sample_size=4,
    threshold_policy='pot_clean',
    pot_q=1e-3,
    pot_init_percentile=98.0,
    telemetry_dir='myresults/cmaes_telemetry',
    telemetry_snapshot_every=1,
    telemetry_stream_path=None,
):
    """CMA-ES ensemble over one of the three coupled encoding/combinator configs.

    Optimises a continuous ensemble configuration against the chosen fitness
    on train; reports final metrics on test.

    Parameters
    ----------
    dataset, entity : str -- logging identifiers.
    train_data, test_data : Dataset -- pre-loaded datasets.
    val_data : Dataset, optional -- held-out validation fold (see
        ga_rf.ensemble_ga.split_train_validation). Drives val_pr_auc/
        val_vus_pr reporting and val_checkpoint; never affects training
        otherwise.
    algorithm_list : list[str] -- detector names; defines weight-vector dim M.
    trained_models : dict[str, model] -- trained detector instances.
    config : {'linear', 'threshold', 'polynomial'} -- coupled config. Default 'linear'.
    fitness : {'f1', 'sigmoid_f1', 'ap', 'range_pr_auc', 'vus_pr'} -- training objective. Default 'f1'.
    k : int, optional -- ExplicitGES target ensemble size; defaults to ~M/2.
    gate_beta : float -- soft-threshold gate steepness (Config B only).
    fit_beta, fit_eta : float -- sigmoid-F1 slope/operating point (fitness='sigmoid_f1' only).
    fit_margin, fit_max_pairs : AP-surrogate margin / pair cap (fitness='ap' only).
    fit_buffer : int, optional -- range-fitness buffer; auto-estimated via ACF if None.
    fit_max_breakpoints : int -- breakpoint sweep cap (fitness='profiled_sigmoid_f1' only).
    fit_vus_stride : int -- buffer stride (fitness='vus_pr' only).
    l1_lambda : float -- L1 strength on polynomial interaction coefficients.
    sigma0 : float, optional -- initial CMA-ES step size; defaults to encoding's own.
    maxiter, popsize, seed : optimiser controls.
    full_covariance : bool -- config='polynomial' only: full vs sep-CMA-ES.
    max_weight_share : float, optional -- cap on one detector's weight share. Applies to
        configs A/B directly, and to config='polynomial''s stage-1
        weight block (their continuous decode has no floor once selected, so without a
        cap CMA-ES can collapse nearly all weight onto one detector).
    bound_tau : bool -- config='threshold' only: sigmoid-bound tau onto the train-score range.
        Default True.
    tau_sigma_ratio : float -- config='threshold', bound_tau=True only: CMA-ES step multiplier
        for the tau block vs the weight block. Default 1.0.
    tau_bound_extend : bool -- config='threshold', bound_tau=True only, requires val_data.
        Widen tau_lo/tau_hi with val's scores. Default False.
    tau_bound_percentile : (float, float) or None -- config='threshold', bound_tau=True only.
        Percentile band for tau_lo/tau_hi. Default (15.0, 85.0); None uses the
        min/max of the training scores.
    continuous : bool -- configs A/B only: see make_config. Default False (discrete 1/k snapping).
    val_checkpoint : bool -- requires val_data. Return the generation that scores best on val
        instead of the train-best. For config='polynomial' (two_stage), applies to stage 2
        (the interaction block) only -- stage 1's weight fit is unaffected. Default False.
    val_check_every : int -- generations between val-checkpoint checks. Default 5.
    two_stage : bool or None -- config='polynomial' only: block-coordinate weight/interaction split.
        None resolves to True iff config='polynomial'.
    w_sigma0, w_maxiter, w_popsize : stage-1 optimiser controls (two_stage).
    eval_vus : bool -- compute full VUS family on test (evaluation only, never trains on it).
    train_inject_rate_multiplier : float -- proxy injection rate multiplier (single-class train only).
    train_inject_mode : {'spike', 'random', 'coe', 'hybrid', 'level_shift', 'correlated_shift',
        'multi_copy', 'multi_copy_goswami5'} -- proxy-anomaly injection mode (single-class
        train only). 'multi_copy' pools COPY_MODES (see cma_es/train_injection.py);
        'multi_copy_goswami5' pools exactly the 5 Goswami-labelled modes (scale/noise/
        cutoff/contextual/speedup), one copy each, no padding. Default 'spike'.
    train_inject_multi_copy_agg : {'min', 'mean'} -- multi_copy per-copy fitness aggregation. Default 'mean'.
    train_inject_pool_size, train_inject_pool_sample_size : int -- multi_copy pool size / per-generation sample size.
    threshold_policy : {'pot_clean', '3sigma_clean', 'composite_f1_train'} -- which
        threshold becomes the headline ``best_f1`` / returned F1. 'pot_clean' (default)
        freezes the learned ensemble and calibrates a Peaks-Over-Threshold extreme-value
        quantile against its score distribution on the real, injection-free train data;
        '3sigma_clean' is the same idea with a plain 3-sigma rule instead of the GPD tail
        fit. 'composite_f1_train' is the old policy: sweeps composite-F1 directly on
        train, which is contaminated by injected proxy anomalies whenever train is
        single-class -- see cma_es/threshold_calibration.py. All three are always
        computed and logged regardless of this choice, for side-by-side comparison.
    pot_q : float -- threshold_policy='pot_clean' only: target tail exceedance
        probability for the POT quantile. Default 1e-3.
    pot_init_percentile : float -- threshold_policy='pot_clean' only: percentile of the
        clean scores used as the GPD's initial threshold u. Default 98.0.
    telemetry_dir : str or None -- output root for run analysis artefacts.
    telemetry_snapshot_every : int -- covariance-snapshot generation interval.

    Returns
    -------
    10-tuple matching genetic_algorithm():
        best_weights_dict, best_f1, best_pr_auc, best_fitness,
        individual_predictions, base_model_predictions_train,
        base_model_predictions_test, y_true_train, y_true_test, 'cmaes'
    """
    if two_stage is None:
        two_stage = (config == 'polynomial')

    M = len(algorithm_list)
    logger.info(
        f"[CMA-ES] dataset={dataset} entity={entity} | config={config} "
        f"fitness={fitness} | M={M} detectors | maxiter={maxiter} seed={seed}"
    )

    t_entry = time.time()

    # 1. Collect base detector score matrices (reuses GA's own helpers).
    logger.info("[CMA-ES] Evaluating individual models on test split...")
    individual_predictions, _, _, _ = evaluate_individual_models(
        algorithm_list, test_data, trained_models, compute_range_metrics=False, dataset=dataset
    )

    def _clean(X):
        return np.nan_to_num(
            np.array(X, dtype=np.float64),
            nan=0.0, posinf=1.0, neginf=0.0,
        )

    # Single-class train split: inject a synthetic proxy anomaly before
    # scoring (never retrains).
    inject_info = None
    S_train_copies = None  # list of (S_i, y_i) per-copy pairs, multi_copy only
    copy_modes = None  # injection mode per S_train_copies entry, multi_copy only
    train_labels = np.asarray(train_data.entities[0].labels).ravel()
    # Clean training data before injection, used by threshold_policy
    # 'pot_clean' and '3sigma_clean'.
    clean_train_data = deepcopy(train_data)
    if len(np.unique(train_labels)) < 2:
        test_labels = np.asarray(test_data.entities[0].labels).ravel()
        anomaly_rate_test = float(np.mean(test_labels > 0))
        logger.warning(
            "[CMA-ES] Single class in train labels — injecting synthetic "
            f"train-proxy anomalies (test anchor rate={anomaly_rate_test:.4f})."
        )
        if train_inject_mode in ('multi_copy', 'multi_copy_goswami5'):
            if train_inject_mode == 'multi_copy_goswami5':
                # One copy per Goswami mode (scale, noise, cutoff, contextual, speedup), see
                # cma_es/train_injection.py.
                copies = inject_train_proxy_anomaly_copies_from_modes(
                    train_data, anomaly_rate_test,
                    modes=GOSWAMI5_MODES,
                    rate_multiplier=train_inject_rate_multiplier, seed=seed,
                )
            else:
                copies = inject_train_proxy_anomaly_copies(
                    train_data, anomaly_rate_test,
                    rate_multiplier=train_inject_rate_multiplier, seed=seed,
                    pool_size=train_inject_pool_size,
                )
            inject_info = {'mode': train_inject_mode, 'copies': [info for _, info in copies]}
            logger.info(f"[CMA-ES] Train-proxy multi-copy injection: {inject_info}")
            copy_modes = [info['copy_mode'] for _, info in copies]

            logger.info("[CMA-ES] Collecting score matrices for each injected copy...")
            S_train_copies = []
            y_true_parts, S_parts = [], []
            for copy_data, copy_info in copies:
                y_i, S_i, _, _ = evaluate_model_consistently(
                    copy_data, trained_models, algorithm_list, is_ensemble=True, dataset=dataset
                )
                S_i = _clean(S_i)
                S_train_copies.append((S_i, y_i))
                y_true_parts.append(y_i)
                S_parts.append(S_i)
            # Pooled view for reporting/telemetry only; optimiser gets
            # S_train_copies directly for min-aggregated fitness.
            y_true_train = np.concatenate(y_true_parts)
            base_model_predictions_train = np.concatenate(S_parts, axis=0)
        else:
            train_data, inject_info = inject_train_proxy_anomalies(
                train_data, anomaly_rate_test,
                rate_multiplier=train_inject_rate_multiplier, seed=seed,
                mode=train_inject_mode,
            )
            logger.info(f"[CMA-ES] Train-proxy injection: {inject_info}")

    if S_train_copies is None:
        logger.info("[CMA-ES] Collecting score matrix for train split...")
        y_true_train, base_model_predictions_train, _, _ = evaluate_model_consistently(
            train_data, trained_models, algorithm_list, is_ensemble=True, dataset=dataset
        )
        base_model_predictions_train = _clean(base_model_predictions_train)

    # Build test matrix from already-computed individual predictions (no re-inference)
    missing = [name for name in algorithm_list if name not in individual_predictions]
    if missing:
        # Weight i belongs to algorithm_list[i]; a dropped detector would shift the columns.
        raise RuntimeError(
            f"[CMA-ES] Detectors {missing} produced no test predictions; the "
            f"score matrix would misalign with algorithm_list. Remove them "
            f"from algorithm_list or fix their evaluation."
        )
    y_true_test = None
    test_cols = []
    for name in algorithm_list:
        yt, ys = individual_predictions[name]
        test_cols.append(ys)
        if y_true_test is None:
            y_true_test = yt
    base_model_predictions_test = np.array(test_cols).T  # (N_test, M)
    base_model_predictions_test = _clean(base_model_predictions_test)

    # Same check for the test scores.
    if base_model_predictions_train.ndim != 2 or base_model_predictions_train.shape[1] != M:
        raise RuntimeError(
            f"[CMA-ES] Train score matrix has shape "
            f"{base_model_predictions_train.shape}, expected (N, {M}) for "
            f"algorithm_list={algorithm_list}. A detector likely failed during "
            f"evaluate_model_consistently and was silently skipped."
        )

    # Per-detector robust standardisation, fit on train only and applied
    # unclipped to test: centre on the median, scale by the interquartile
    # range. Mean/std are not used because a single extreme training score
    # inflates the std and flattens the detector. arcsinh keeps the order but
    # bounds extreme test scores, which would otherwise swamp a weighted sum.
    train_center = np.median(base_model_predictions_train, axis=0)
    q1, q3 = np.percentile(base_model_predictions_train, [25, 75], axis=0)
    train_spread = q3 - q1
    train_spread = np.where(train_spread > 0, train_spread, base_model_predictions_train.std(axis=0))
    train_spread = np.where(train_spread > 0, train_spread, 1.0)

    def _scale(X):
        return np.arcsinh((X - train_center[None, :]) / train_spread[None, :])

    base_model_predictions_train = _scale(base_model_predictions_train)
    base_model_predictions_test = _scale(base_model_predictions_test)  # deliberately not clipped
    if S_train_copies is not None:
        S_train_copies = [(_scale(S_i), y_i) for S_i, y_i in S_train_copies]

    # Held-out val-fold score matrix, computed before optimisation so
    # val_checkpoint can use it too.
    y_true_val, base_model_predictions_val = None, None
    val_injected = False
    if val_data is not None:
        val_labels = np.asarray(val_data.entities[0].labels).ravel()
        if len(np.unique(val_labels)) < 2:
            # Independent seed offset -- val gets its own injected draw, not train's.
            val_anomaly_rate_test = float(np.mean(y_true_test > 0))
            val_data, val_inject_info = inject_train_proxy_anomalies(
                val_data, val_anomaly_rate_test,
                rate_multiplier=train_inject_rate_multiplier,
                seed=seed + 1_000_003, mode=train_inject_mode,
            )
            val_injected = True
            logger.info(f"[CMA-ES] Val-proxy injection: {val_inject_info}")

        y_true_val, base_model_predictions_val, _, _ = evaluate_model_consistently(
            val_data, trained_models, algorithm_list, is_ensemble=True, dataset=dataset
        )
        base_model_predictions_val = _scale(_clean(base_model_predictions_val))

    # Clean training scores (no injection), the calibration input of
    # threshold_policy 'pot_clean' and '3sigma_clean'.
    if inject_info is not None or S_train_copies is not None:
        _, clean_train_scores_raw, _, _ = evaluate_model_consistently(
            clean_train_data, trained_models, algorithm_list,
            is_ensemble=True, dataset=dataset,
        )
        clean_train_scores = _scale(_clean(clean_train_scores_raw))
    else:
        # No injection (train has real anomalies): the training scores are clean.
        clean_train_scores = base_model_predictions_train

    scoring_elapsed = time.time() - t_entry

    # 2-3. Optimise the ensemble configuration with CMA-ES (fit on train).
    if fitness in ('range_pr_auc', 'vus_pr') and fit_buffer is None:
        try:
            train_series = np.asarray(
                train_data.entities[0].Y, dtype=np.float64
            )
            fit_buffer = estimate_buffer_length(train_series)
            logger.info(
                f"[CMA-ES] Range-fitness buffer from ACF dominant period: {fit_buffer}"
            )
        except Exception as exc:  # fall back to the fitness's length heuristic
            logger.warning(
                f"[CMA-ES] Could not estimate ACF buffer ({exc}); "
                "range fitness will use its series-length fallback."
            )

    # Either the pooled array or S_train_copies (multi_copy mode) -- see optimizer.py.
    S_for_optimizer = S_train_copies if S_train_copies is not None else base_model_predictions_train
    y_for_optimizer = y_true_train

    logger.info(f"[CMA-ES] Starting optimisation (config={config}, fitness={fitness})...")
    recorder = TelemetryRecorder(snapshot_every=telemetry_snapshot_every,
                                 stream_path=telemetry_stream_path)
    t0 = time.time()
    if two_stage:
        if config != 'polynomial':
            raise ValueError(
                f"two_stage=True only applies to config='polynomial' "
                f"(block-coordinate weight/interaction split); got config={config!r}."
            )
        best_params, encoding, combinator, es, n_evals = optimize_ensemble_staged(
            S_for_optimizer, y_for_optimizer, M,
            fitness=fitness, k=k,
            fit_beta=fit_beta, fit_eta=fit_eta,
            fit_margin=fit_margin, fit_max_pairs=fit_max_pairs,
            fit_buffer=fit_buffer, fit_max_breakpoints=fit_max_breakpoints,
            fit_vus_stride=fit_vus_stride,
            l1_lambda=l1_lambda,
            w_sigma0=w_sigma0, w_maxiter=w_maxiter, w_popsize=w_popsize,
            int_sigma0=sigma0, int_maxiter=maxiter, int_popsize=popsize,
            seed=seed, full_covariance=full_covariance,
            max_weight_share=max_weight_share,
            multi_copy_agg=train_inject_multi_copy_agg,
            multi_copy_sample_size=train_inject_pool_sample_size,
            S_val=(base_model_predictions_val if val_checkpoint else None),
            y_val=(y_true_val if val_checkpoint else None),
            val_check_every=val_check_every,
            telemetry=recorder,
        )
    else:
        best_params, encoding, combinator, es, n_evals = optimize_ensemble(
            S_for_optimizer, y_for_optimizer, M,
            config=config, fitness=fitness,
            k=k, gate_beta=gate_beta,
            fit_beta=fit_beta, fit_eta=fit_eta,
            fit_margin=fit_margin, fit_max_pairs=fit_max_pairs,
            fit_buffer=fit_buffer, fit_max_breakpoints=fit_max_breakpoints,
            fit_vus_stride=fit_vus_stride,
            l1_lambda=l1_lambda,
            sigma0=sigma0, maxiter=maxiter, popsize=popsize, seed=seed,
            full_covariance=full_covariance,
            max_weight_share=max_weight_share,
            bound_tau=bound_tau,
            tau_sigma_ratio=tau_sigma_ratio,
            multi_copy_agg=train_inject_multi_copy_agg,
            multi_copy_sample_size=train_inject_pool_sample_size,
            S_val=(base_model_predictions_val if val_checkpoint else None),
            y_val=(y_true_val if val_checkpoint else None),
            val_check_every=val_check_every,
            tau_bound_scores=(base_model_predictions_val if tau_bound_extend else None),
            tau_bound_percentile=tau_bound_percentile,
            continuous=continuous,
            copy_modes=copy_modes,
            telemetry=recorder,
        )
    elapsed = time.time() - t0
    logger.info(
        f"[CMA-ES] Finished in {elapsed:.2f}s | dim={encoding.dim} | "
        f"{n_evals} fitness evals | stop: {es.result.stop}"
    )
    val_checkpoint_info = getattr(es, 'val_checkpoint', None)
    if val_checkpoint_info is not None:
        logger.info(
            f"[CMA-ES] Val checkpoint: generation {val_checkpoint_info['generation']} "
            f"(val fitness={val_checkpoint_info['score']:.4f}) selected over the "
            f"train-best candidate."
        )
    final_copy_diag = getattr(es, 'final_copy_diagnostics', None)
    if final_copy_diag is not None:
        worst_mode, worst_val = min(final_copy_diag, key=lambda t: t[1])
        logger.info(
            f"[CMA-ES] Final candidate per-copy fitness "
            f"(agg={train_inject_multi_copy_agg}): "
            f"{[(m, round(v, 5)) for m, v in final_copy_diag]} | worst mode={worst_mode!r}"
        )

    best_w = best_params['w']
    weight_report = {algorithm_list[i]: round(float(best_w[i]), 4) for i in range(M)}
    logger.info(f"[CMA-ES] Best weights: {weight_report}")
    if 'tau' in best_params:
        tau_report = {algorithm_list[i]: round(float(best_params['tau'][i]), 4) for i in range(M)}
        logger.info(f"[CMA-ES] Learned thresholds tau: {tau_report}")
    if 'W_int' in best_params and encoding.n_pairs > 0:
        W_int = best_params['W_int']
        top = np.argsort(-np.abs(W_int))[:5]
        top_pairs = {
            f"{algorithm_list[encoding.pairs[t][0]]}*{algorithm_list[encoding.pairs[t][1]]}":
                round(float(W_int[t]), 4)
            for t in top
        }
        logger.info(f"[CMA-ES] Top interaction coefficients: {top_pairs}")

    # 4. Threshold handling + metrics.
    t_eval = time.time()
    y_scores_train = combinator.combine(base_model_predictions_train, best_params)
    y_scores_test = combinator.combine(base_model_predictions_test, best_params)
    best_pr_auc = prauc(y_true_test, y_scores_test)   # threshold-free, primary metric

    # Point-adjusted F1 -- reference only, not headline.
    train_f1_adjusted, train_thresh = _threshold_search_f1_adjusted(y_scores_train, y_true_train)

    # Oracle: threshold swept on test itself. Upper bound only.
    test_f1_oracle, oracle_thresh = _threshold_search_f1_adjusted(y_scores_test, y_true_test)

    train_f1_composite, train_thresh_composite = composite_f1_best(y_true_train, y_scores_train)
    test_f1_composite_oracle, _ = composite_f1_best(y_true_test, y_scores_test)  # upper bound only

    # Rank correlation between each detector's AP on the training labels and on
    # the test labels (independent of the ensemble weights).
    bias_rho, bias_pval = bias_rank_correlation(
        base_model_predictions_train, y_true_train, base_model_predictions_test, y_true_test)

    # Headline: train-fit threshold applied to test (no test-label leakage).
    test_f1_transfer, _, _ = composite_f1_at_threshold(
        y_true_test, y_scores_test, train_thresh_composite)

    logger.info(
        f"[CMA-ES] Train F1 (composite-event)={train_f1_composite:.4f} "
        f"(point-adjusted={train_f1_adjusted:.4f}, thr={train_thresh_composite:.3f})"
    )
    logger.info(
        f"[CMA-ES] Test  F1 (train-threshold transfer)={test_f1_transfer:.4f} | "
        f"oracle upper bound={test_f1_composite_oracle:.4f} "
        f"(point-adjusted oracle={test_f1_oracle:.4f})"
    )
    logger.info(f"[CMA-ES] Test  PR-AUC={best_pr_auc:.4f} (threshold-free, primary)")

    # Calibrate the threshold on the clean training scores rather than on the
    # injected training labels (see cma_es/threshold_calibration.py).
    y_scores_clean_train = combinator.combine(clean_train_scores, best_params)

    threshold_report = frozen_threshold_report(
        y_scores_clean_train, y_true_test, y_scores_test,
        q=pot_q, init_percentile=pot_init_percentile, clean_train_labels=train_labels)
    test_f1_transfer_pot = threshold_report['test_f1_transfer_pot_clean']
    test_f1_transfer_3sigma = threshold_report['test_f1_transfer_3sigma_clean']

    logger.info(
        f"[CMA-ES] Test  F1 (POT frozen threshold, clean-train)={test_f1_transfer_pot:.4f} "
        f"[thr={threshold_report['frozen_threshold_pot']:.4f}, "
        f"{threshold_report['pot_fit_info']['method']}] | "
        f"(3-sigma frozen)={test_f1_transfer_3sigma:.4f} "
        f"[thr={threshold_report['frozen_threshold_3sigma']:.4f}] | "
        f"(composite-F1-on-train, contaminated)={test_f1_transfer:.4f}"
    )

    # "Evaluate-rich": full VUS family on test only, never trained on.
    vus = None
    vus_window = None
    if eval_vus:
        try:
            test_series = np.asarray(test_data.entities[0].Y, dtype=np.float64)
            vus_window = estimate_buffer_length(test_series)
            vus = get_range_vus_roc(
                _minmax(y_scores_test), y_true_test, vus_window
            )
            logger.info(
                f"[CMA-ES] Test  VUS-PR={vus['VUS_PR']:.4f} "
                f"VUS-ROC={vus['VUS_ROC']:.4f} | "
                f"R-AUC-PR={vus['R_AUC_PR']:.4f} R-AUC-ROC={vus['R_AUC_ROC']:.4f} "
                f"(window={vus_window})"
            )
        except Exception as exc:
            logger.warning(f"[CMA-ES] VUS evaluation failed: {exc}")

    # Val-fold metrics for cross-config comparison; reporting only.
    # Threshold-free, reuses the score matrix above.
    val_pr_auc = None
    val_vus_pr = None
    val_vus_window = None
    if base_model_predictions_val is not None:
        try:
            y_scores_val = combinator.combine(base_model_predictions_val, best_params)
            val_pr_auc = prauc(y_true_val, y_scores_val)
            logger.info(f"[CMA-ES] Val   PR-AUC={val_pr_auc:.4f} (threshold-free)")

            if eval_vus:
                val_series = np.asarray(val_data.entities[0].Y, dtype=np.float64)
                val_vus_window = estimate_buffer_length(val_series)
                val_vus = get_range_vus_roc(_minmax(y_scores_val), y_true_val, val_vus_window)
                val_vus_pr = val_vus['VUS_PR']
                logger.info(f"[CMA-ES] Val   VUS-PR={val_vus_pr:.4f} (window={val_vus_window})")
        except Exception as exc:
            logger.warning(f"[CMA-ES] Val-fold evaluation failed: {exc}")

    best_f1 = select_headline_f1(threshold_policy, test_f1_transfer, threshold_report)  # headline, not test_f1_composite_oracle

    evaluation_elapsed = time.time() - t_eval

    # 5. Persist analysis artefacts, then return.
    best_weights_dict = {algorithm_list[i]: float(best_w[i]) for i in range(M)}
    best_thresholds_dict = (
        {algorithm_list[i]: float(best_params['tau'][i]) for i in range(M)}
        if 'tau' in best_params else None)

    if telemetry_dir is not None:
        try:
            out_dir = os.path.join(telemetry_dir, str(dataset), str(entity))
            os.makedirs(out_dir, exist_ok=True)
            prefix = os.path.join(out_dir, f"{config}_{fitness}_seed{seed}")
            extra = {
                'dataset': str(dataset), 'entity': str(entity),
                'config': config, 'fitness': fitness,
                'M': M, 'dim': encoding.dim, 'k': encoding.k,
                'gate_beta': gate_beta, 'fit_beta': fit_beta, 'fit_eta': fit_eta,
                'bound_tau': bool(bound_tau), 'tau_sigma_ratio': tau_sigma_ratio,
                'tau_bound_extend': bool(tau_bound_extend),
                'tau_bound_percentile': tau_bound_percentile,
                'continuous': bool(continuous),
                'fit_margin': fit_margin, 'fit_buffer': fit_buffer,
                'fit_max_breakpoints': fit_max_breakpoints,
                'fit_vus_stride': fit_vus_stride,
                'l1_lambda': l1_lambda, 'maxiter': maxiter, 'seed': seed,
                'full_covariance': bool(full_covariance),
                'two_stage': bool(two_stage),
                'w_sigma0': w_sigma0 if two_stage else None,
                'w_maxiter': w_maxiter if two_stage else None,
                'w_popsize': w_popsize if two_stage else None,
                'dim_names': dimension_names(encoding, list(algorithm_list)),
                'algorithm_list': list(algorithm_list),
                'weights': best_weights_dict,
                'thresholds': best_thresholds_dict,
                'train_f1': train_f1_composite, 'train_threshold': train_thresh,
                'train_f1_adjusted': train_f1_adjusted,
                'train_threshold_composite': train_thresh_composite,
                'test_f1_oracle': test_f1_oracle,  # upper bound
                'oracle_threshold': oracle_thresh,
                'test_f1_composite_oracle': test_f1_composite_oracle,  # upper bound
                'test_f1_transfer': test_f1_transfer,  # composite-F1-on-train, contaminated
                **threshold_report,
                'threshold_policy': threshold_policy,
                'best_f1': best_f1,  # headline == the policy above's F1
                'final_copy_diagnostics': getattr(es, 'final_copy_diagnostics', None),
                'test_pr_auc': best_pr_auc,  # unadjusted (segment_adjust=False)
                'bias_rank_correlation': bias_rho, 'bias_rank_correlation_pval': bias_pval,
                'vus': vus, 'vus_window': vus_window,
                'val_pr_auc': val_pr_auc, 'val_vus_pr': val_vus_pr,
                'val_vus_window': val_vus_window, 'val_injected': val_injected,
                'val_checkpoint': val_checkpoint_info,
                'n_train': int(len(y_true_train)), 'n_test': int(len(y_true_test)),
                'anomaly_rate_train': float(np.mean(y_true_train)),
                'anomaly_rate_test': float(np.mean(y_true_test)),
                'scoring_wall_time_s': scoring_elapsed,
                'optimisation_wall_time_s': elapsed,
                'evaluation_wall_time_s': evaluation_elapsed,
                'total_wall_time_s': time.time() - t_entry,
                'train_injection': inject_info,
            }
            # Raw scores and labels, aligned with algorithm_list, so curves can be redrawn
            # without re-running.
            raw_arrays = {
                'y_true_train': y_true_train.astype(np.int8),
                'y_scores_train': y_scores_train.astype(np.float32),
                'base_model_predictions_train': base_model_predictions_train.astype(np.float32),
                'y_true_test': y_true_test.astype(np.int8),
                'y_scores_test': y_scores_test.astype(np.float32),
                'base_model_predictions_test': base_model_predictions_test.astype(np.float32),
            }
            npz_path, json_path = recorder.save(
                prefix, extra_summary=extra, extra_arrays=raw_arrays)
            logger.info(f"[CMA-ES] Telemetry written: {npz_path} + {json_path}")
        except Exception as exc:
            logger.warning(f"[CMA-ES] Telemetry export failed: {exc}")

    return (
        best_weights_dict,
        best_f1,
        best_pr_auc,
        best_f1,                       # fitness == best_f1, same convention as GA
        individual_predictions,
        base_model_predictions_train,
        base_model_predictions_test,
        y_true_train,
        y_true_test,
        'cmaes',
    )
