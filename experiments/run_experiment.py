"""Experiment worker for the CMA-ES study. Launched by run_pool.py as a
subprocess: python experiments/run_experiment.py <run_dir>. Reads
<run_dir>/spec.json, executes the run, maintains <run_dir>/status.json.

Four modes: synthetic, dataset (real CMA-ES run), ga_baseline (RAMSeS's
GA-Ens), naive_baseline (comparison floors).
"""
import fcntl
import json
import os
import sys
import time
import traceback
import uuid
from concurrent.futures import ProcessPoolExecutor, as_completed

REPO_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, REPO_ROOT)

import numpy as np  # noqa: E402


def _limit_worker_threads():
    """ProcessPoolExecutor initializer: makes each worker single-threaded in
    its linear algebra, so that n_parallel workers do not oversubscribe the
    cores. Runs before any BLAS work in the worker.
    """
    import os
    for var in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS',
                'NUMEXPR_NUM_THREADS', 'VECLIB_MAXIMUM_THREADS'):
        os.environ[var] = '1'
    try:
        import torch
        torch.set_num_threads(1)
    except ImportError:
        pass


def write_status(run_dir, **fields):
    path = os.path.join(run_dir, 'status.json')
    # flock serializes the read-modify-write across processes (worker and
    # orchestrator both write), so no writer overwrites a newer status.
    lock_path = f"{path}.lock"
    with open(lock_path, 'w', encoding='utf-8') as lock_f:
        fcntl.flock(lock_f, fcntl.LOCK_EX)
        try:
            status = {}
            if os.path.exists(path):
                with open(path, encoding='utf-8') as f:
                    status = json.load(f)
            status.update(fields)
            tmp = f"{path}.{os.getpid()}.{uuid.uuid4().hex[:8]}.tmp"
            with open(tmp, 'w', encoding='utf-8') as f:
                json.dump(status, f, indent=2, default=str)
            os.replace(tmp, path)
        finally:
            fcntl.flock(lock_f, fcntl.LOCK_UN)


def make_synthetic(spec):
    """Planted-perfect-detector problem with a train and a test split."""
    rng = np.random.default_rng(int(spec.get('data_seed', 0)))
    N = int(spec.get('n_points', 2000))
    M = int(spec.get('n_detectors', 6))
    rate = float(spec.get('anomaly_rate', 0.12))
    perfect_idx = int(spec.get('perfect_idx', 2))
    noise = float(spec.get('perfect_noise', 0.0))   # 0 = exactly the labels

    def split(n):
        y = (rng.random(n) < rate).astype(int)
        X = rng.random((n, M)).astype(np.float32)
        s = y.astype(np.float32)
        if noise > 0:
            s = np.clip(s + rng.normal(0, noise, size=n), 0, 1).astype(np.float32)
        X[:, perfect_idx] = s
        return X, y

    X_train, y_train = split(N)
    X_test, y_test = split(N)
    names = [f"det{i}" + ("*" if i == perfect_idx else "") for i in range(M)]
    return X_train, y_train, X_test, y_test, names


def cmaes_kwargs(spec):
    """Translate a spec into optimize_ensemble/cmaes_ensemble keyword args."""
    kw = dict(
        config=spec['config'],
        fitness=spec['fitness'],
        maxiter=int(spec.get('maxiter', 200)),
        seed=int(spec.get('seed', 42)),
        l1_lambda=float(spec.get('l1_lambda', 0.0)),
        gate_beta=float(spec.get('gate_beta', 10.0)),
        fit_beta=float(spec.get('fit_beta', 10.0)),
        fit_eta=float(spec.get('fit_eta', 0.5)),
        fit_margin=float(spec.get('fit_margin', 0.05)),
        fit_max_pairs=int(spec.get('fit_max_pairs', 1_000_000)),
        fit_max_breakpoints=int(spec.get('fit_max_breakpoints', 200)),
        full_covariance=bool(spec.get('full_covariance', True)),
    )
    # Full-covariance runs store one (d, d) covariance snapshot per recorded
    # generation; cap the stored count at about 40 to bound the file size.
    # spec['telemetry_snapshot_every'] overrides.
    kw['telemetry_snapshot_every'] = int(
        spec.get('telemetry_snapshot_every') or max(1, kw['maxiter'] // 40))
    if spec.get('k'):
        kw['k'] = int(spec['k'])
    if spec.get('popsize'):
        kw['popsize'] = int(spec['popsize'])
    if spec.get('sigma0'):
        kw['sigma0'] = float(spec['sigma0'])
    if spec.get('fit_buffer'):
        kw['fit_buffer'] = int(spec['fit_buffer'])
    if spec.get('fit_vus_stride'):
        kw['fit_vus_stride'] = int(spec['fit_vus_stride'])
    if spec.get('max_weight_share'):
        kw['max_weight_share'] = float(spec['max_weight_share'])
    # config='threshold' only -- see cma_es.config.make_config's bound_tau.
    if spec.get('bound_tau') is not None:
        kw['bound_tau'] = bool(spec['bound_tau'])
    if spec.get('tau_sigma_ratio'):
        kw['tau_sigma_ratio'] = float(spec['tau_sigma_ratio'])
    # Requires use_val_threshold=True -- see cmaes_ensemble's tau_bound_extend.
    if spec.get('tau_bound_extend') is not None:
        kw['tau_bound_extend'] = bool(spec['tau_bound_extend'])
    # config='threshold' with bound_tau=True only: [lo_pct, hi_pct] overrides
    # the tau bound percentiles, null disables the bound.
    if 'tau_bound_percentile' in spec:
        val = spec['tau_bound_percentile']
        kw['tau_bound_percentile'] = None if val is None else (float(val[0]), float(val[1]))
    # configs 'linear'/'threshold' only -- see make_config's continuous.
    if spec.get('continuous') is not None:
        kw['continuous'] = bool(spec['continuous'])
    # Requires use_val_threshold=True -- see cmaes_ensemble's val_checkpoint.
    if spec.get('val_checkpoint') is not None:
        kw['val_checkpoint'] = bool(spec['val_checkpoint'])
    if spec.get('val_check_every'):
        kw['val_check_every'] = int(spec['val_check_every'])
    if spec.get('inject_rate_multiplier'):
        kw['train_inject_rate_multiplier'] = float(spec['inject_rate_multiplier'])
    if spec.get('inject_mode'):
        kw['train_inject_mode'] = spec['inject_mode']
    if spec.get('threshold_policy'):
        kw['threshold_policy'] = spec['threshold_policy']
    if spec.get('pot_q'):
        kw['pot_q'] = float(spec['pot_q'])
    if spec.get('pot_init_percentile'):
        kw['pot_init_percentile'] = float(spec['pot_init_percentile'])
    if spec.get('multi_copy_agg'):
        kw['train_inject_multi_copy_agg'] = spec['multi_copy_agg']
    if spec.get('multi_copy_pool_size'):
        kw['train_inject_pool_size'] = int(spec['multi_copy_pool_size'])
    if 'multi_copy_sample_size' in spec:
        # null disables per-generation resampling (see optimizer._run_cma).
        v = spec['multi_copy_sample_size']
        kw['train_inject_pool_sample_size'] = None if v is None else int(v)
    # Two-stage polynomial fit (config='polynomial'): w_* control stage 1 (the
    # weight block), maxiter/popsize/sigma0/l1_lambda stage 2 (the interactions).
    # two_stage is passed only when the spec sets it, so cmaes_ensemble's default
    # applies otherwise.
    if spec.get('two_stage') is not None:
        kw['two_stage'] = bool(spec['two_stage'])
    if spec.get('w_maxiter'):
        kw['w_maxiter'] = int(spec['w_maxiter'])
    if spec.get('w_popsize'):
        kw['w_popsize'] = int(spec['w_popsize'])
    if spec.get('w_sigma0'):
        kw['w_sigma0'] = float(spec['w_sigma0'])
    return kw


def run_synthetic(run_dir, spec):
    from cma_es import optimize_ensemble, TelemetryRecorder, dimension_names
    from cma_es.fitness import _threshold_search_f1_adjusted
    from shared.metrics import prauc, composite_f1_best

    write_status(run_dir, phase='building synthetic problem')
    X_train, y_train, X_test, y_test, names = make_synthetic(spec)
    M = X_train.shape[1]

    rec = TelemetryRecorder(
        snapshot_every=int(spec.get('telemetry_snapshot_every', 1)),
        stream_path=os.path.join(run_dir, 'stream.json'),
    )
    write_status(run_dir, phase='optimising', detectors=names)
    t0 = time.time()
    opt_kwargs = cmaes_kwargs(spec)
    opt_kwargs.pop('telemetry_snapshot_every', None)  # already consumed by TelemetryRecorder above
    params, encoding, combinator, es, n_evals = optimize_ensemble(
        X_train, y_train, M, telemetry=rec, **opt_kwargs
    )
    elapsed = time.time() - t0

    write_status(run_dir, phase='evaluating')
    s_train = combinator.combine(X_train, params)
    s_test = combinator.combine(X_test, params)
    # Point-adjusted F1 (RAMSeS convention) — same as the dataset path and GA-Ens.
    train_f1, train_thr = _threshold_search_f1_adjusted(s_train, y_train)
    oracle_f1, _ = _threshold_search_f1_adjusted(s_test, y_test)
    # Composite event F1 too — same convention GA-Ens reports (see ensemble.py).
    comp_oracle, _ = composite_f1_best(y_test, s_test)
    pr = prauc(y_test, s_test)

    extra = {
        'mode': 'synthetic', 'detectors': names,
        'dim_names': dimension_names(encoding, names),
        'weights': {names[i]: float(params['w'][i]) for i in range(M)},
        'train_f1': train_f1,
        'test_f1_oracle': oracle_f1, 'test_pr_auc': float(pr),
        'test_f1_composite_oracle': float(comp_oracle),
        'optimisation_wall_time_s': elapsed,
    }
    rec.save(os.path.join(run_dir, 'telemetry'), extra_summary={**spec, **extra})
    write_status(
        run_dir, phase='done',
        results={
            'train_f1': round(train_f1, 4),
            'test_f1_oracle': round(oracle_f1, 4),
            'test_f1_composite_oracle': round(float(comp_oracle), 4),
            'test_pr_auc': round(float(pr), 4),
            'n_evals': n_evals, 'n_generations': int(es.countiter),
            'stop': {str(k): str(v) for k, v in dict(es.result.stop).items()},
            'wall_time_s': round(elapsed, 2),
            'weights': extra['weights'],
        },
    )


def load_dataset_and_models(run_dir, spec):
    """Shared data/model loading for the ``dataset`` and ``ga_baseline``
    modes, so both optimisers see byte-identical train/test splits and
    detector pools — the only fair basis for comparing their results."""
    import copy
    import torch as t
    from shared.datasets.load import load_data
    from shared.model_selection.inject_anomalies import Inject
    from shared.utils.utils import get_args_from_cmdline

    argv_backup, sys.argv = sys.argv, sys.argv[:1]
    try:
        args = get_args_from_cmdline()
    finally:
        sys.argv = argv_backup
    dataset = spec['dataset']
    entity = str(spec['entity'])
    if spec.get('inject_anomalies', False) and not spec.get('anomaly_types'):
        # No default injection type: the available types differ strongly in rate and
        # shape, so the spec must name one.
        raise ValueError(
            "inject_anomalies=True requires anomaly_types to be set explicitly "
            "(e.g. anomaly_types=['flip']) — see Model_Selection/anomaly_"
            "parameters.py:ANOMALY_PARAM_GRID for the available types."
        )
    data_dir = spec.get('dataset_path') or args['dataset_path']
    models_root = spec.get('trained_model_path') or args['trained_model_path']
    if spec.get('proxy_holdout'):
        # Injection on data the detectors were not fitted on (proxy_holdout_split.py).
        from experiments.proxy_holdout_split import holdout_models_root
        models_root = holdout_models_root(models_root)
    # The thesis detector pool (Table 5.3, M = 10), used when a spec names no
    # model_instances. Every stored thesis spec lists it explicitly.
    instances = spec.get('model_instances') or [
        'LOF_1', 'KNN_1', 'CBLOF_1', 'IFOREST_1', 'RM_1',
        'RNN_1', 'AUTOENCODER_1', 'HBOS_1', 'LODA_1', 'MCD_1',
    ]

    write_status(run_dir, phase='loading data')
    if spec.get('real_label_split'):
        # Real-label study: fit on the first part of the entity's labeled series and
        # evaluate on the rest (real_label_split.py). The detectors stay those trained
        # on the anomaly-free training split.
        from experiments.real_label_split import load_chronological_split
        train_data, test_data = load_chronological_split(dataset, entity, data_dir)
    else:
        train_data = load_data(dataset=dataset, group='train', entities=entity,
                               downsampling=10, min_length=256, root_dir=data_dir,
                               normalize=True, verbose=False)
        test_data = load_data(dataset=dataset, group='test', entities=entity,
                              downsampling=10, min_length=256, root_dir=data_dir,
                              normalize=True, verbose=False)
    if not train_data.entities or not test_data.entities:
        raise RuntimeError(f"could not load dataset={dataset} entity={entity} "
                           f"from {data_dir}")

    if spec.get('proxy_holdout'):
        from experiments.proxy_holdout_split import holdout_part
        train_data = holdout_part(train_data)

    if spec.get('inject_anomalies', False):
        write_status(run_dir, phase='injecting synthetic anomalies')
        anomaly_list = spec['anomaly_types']   # validated non-empty above
        train_data, _ = Inject(copy.deepcopy(train_data), anomaly_list)
        test_data, _ = Inject(copy.deepcopy(test_data), anomaly_list)

    # Written before the slow phases so the anomaly rate and series length are
    # visible while the run is in progress.
    y_train_labels = np.asarray(train_data.entities[0].labels)
    y_test_labels = np.asarray(test_data.entities[0].labels)
    write_status(
        run_dir,
        n_train=int(y_train_labels.size), n_test=int(y_test_labels.size),
        anomaly_rate_train=float(np.mean(y_train_labels > 0)),
        anomaly_rate_test=float(np.mean(y_test_labels > 0)),
    )

    write_status(run_dir, phase='loading trained models')
    models_dir = os.path.join(models_root, dataset, entity)
    trained = {}
    for name in instances:
        path = os.path.join(models_dir, f"{name}.pth")
        if not os.path.exists(path):
            continue
        with open(path, 'rb') as fh:
            model = t.load(fh, weights_only=False)
            try:
                model.eval()
            except AttributeError:
                pass
            trained[name] = model
    if not trained:
        raise RuntimeError(f"no trained models found in {models_dir}")
    loaded = list(trained.keys())
    write_status(run_dir, detectors=loaded)
    return dataset, entity, train_data, test_data, loaded, trained


# Telemetry summary fields copied into each run's results dict.
TELEMETRY_RESULT_FIELDS = (
    'train_f1', 'train_f1_adjusted', 'test_f1_oracle',
    'test_f1_composite_oracle', 'test_f1_transfer',
    'test_f1_transfer_pot_clean', 'test_f1_transfer_3sigma_clean',
    'frozen_threshold_pot', 'frozen_threshold_3sigma', 'pot_fit_info', 'threshold_policy',
    'final_copy_diagnostics',
    'bias_rank_correlation', 'bias_rank_correlation_pval',
    'train_threshold', 'train_threshold_composite', 'oracle_threshold', 'vus', 'vus_window',
    'val_pr_auc', 'val_vus_pr', 'val_vus_window', 'val_injected', 'val_checkpoint',
    'n_generations', 'n_evals', 'stop', 'fbest', 'sigma_final', 'cond_final',
    'axis_ratio_final', 'support_final', 'onehot_rate_first_gen',
    'onehot_rate_last_gen', 'peak_rss_mb', 'mem_rss_mb_last_gen', 'dim', 'k', 'M',
    'n_train', 'n_test', 'anomaly_rate_train', 'anomaly_rate_test',
    'scoring_wall_time_s', 'optimisation_wall_time_s', 'evaluation_wall_time_s',
    'total_wall_time_s', 'full_covariance',
    # flat-landscape / ranking-degeneracy summary
    'flat_generations', 'flat_generation_fraction', 'mean_unique_fitness_ratio',
    'mean_top_tie_fraction', 'mean_fitness_entropy', 'max_stall_streak',
    'max_best_repeat_run',
)


def run_dataset_result(run_dir, spec):
    """CMA-ES on one dataset/entity. Returns the results dict without writing
    the terminal 'done' status, so ``run_all_entities`` can call this once per
    entity and aggregate; ``run_dataset`` (single-entity mode) wraps it.

    ``spec['_stream_path']`` (set by ``run_all_entities``) redirects the live
    telemetry stream to a per-entity file so batch sub-runs don't overwrite
    each other's live history — every sub-run stays inspectable afterwards.

    ``spec['use_val_threshold']`` (default ``False``): opt into carving a
    validation fold off train (``split_train_validation``, sized by
    ``spec['val_fraction']``) for comparison sweeps.
    """
    from cma_es import cmaes_ensemble
    from ga_rf.ensemble_ga import split_train_validation

    t_load = time.time()
    dataset, entity, train_data, test_data, loaded, trained = \
        load_dataset_and_models(run_dir, spec)
    model_load_elapsed = time.time() - t_load

    val_data = None
    if bool(spec.get('use_val_threshold', False)):
        val_fraction = float(spec.get('val_fraction', 0.2))
        write_status(run_dir, phase='splitting train/validation fold')
        train_data, val_data = split_train_validation(train_data, val_fraction)

    write_status(run_dir, phase='optimising (see run.log)')
    t0 = time.time()
    result = cmaes_ensemble(
        dataset, entity, train_data, test_data, loaded, trained,
        val_data=val_data,
        eval_vus=bool(spec.get('eval_vus', True)),
        telemetry_dir=os.path.join(run_dir, 'telemetry'),
        telemetry_stream_path=spec.get('_stream_path')
                              or os.path.join(run_dir, 'stream.json'),
        **cmaes_kwargs(spec),
    )
    elapsed = time.time() - t0
    (best_weights, best_f1, best_pr_auc, *_rest) = result
    out = {
        'best_f1': round(float(best_f1), 4),
        'test_pr_auc': round(float(best_pr_auc), 4),
        'wall_time_s': round(elapsed, 2),
        'model_load_wall_time_s': round(model_load_elapsed, 2),
        'weights': {k: round(float(v), 4) for k, v in best_weights.items()},
    }
    summary_path = os.path.join(
        run_dir, 'telemetry', str(dataset), str(entity),
        f"{spec['config']}_{spec['fitness']}_seed{int(spec.get('seed', 42))}.json")
    if os.path.exists(summary_path):
        with open(summary_path, encoding='utf-8') as f:
            summary = json.load(f)
        out.update({k: summary[k] for k in TELEMETRY_RESULT_FIELDS if k in summary})
    return out


def run_dataset(run_dir, spec):
    write_status(run_dir, phase='done', results=run_dataset_result(run_dir, spec))


def run_ga_baseline_result(run_dir, spec):
    """RAMSeS's GA-Ens baseline, on the same data/model loading path as
    run_dataset so the comparison against CMA-ES is apples-to-apples.
    Returns the results dict without writing the terminal 'done' status
    (run_ga_baseline wraps it for single-entity mode). Entities on which
    no validation cut with anomalies on both sides exists raise
    DegenerateHoldoutError and are reported as failed (Section 5.1.3).
    """
    import matplotlib
    matplotlib.use('Agg')   # headless subprocess; Ensemble_GA builds (unsaved) figures
    from ga_rf.ensemble_ga import genetic_algorithm

    dataset, entity, train_data, real_test_data, loaded, trained = \
        load_dataset_and_models(run_dir, spec)

    # GA-Ens rates candidates on a validation fold by default (see
    # genetic_algorithm's val_fraction); use_val_threshold=False disables it.
    val_fraction = None
    if bool(spec.get('use_val_threshold', True)):
        val_fraction = float(spec.get('val_fraction', 0.2))

    population_size = int(spec.get('population_size', 20))
    generations = int(spec.get('generations', 20))
    mutation_rate = float(spec.get('mutation_rate', 0.1))
    meta_model_type = spec.get('meta_model_type', 'rf')
    # Same seed as the CMA-ES run on this entity, hence the same injected training anomalies.
    seed = int(spec.get('seed', 42))
    train_inject_rate_multiplier = (
        float(spec['inject_rate_multiplier']) if spec.get('inject_rate_multiplier') else 1.0
    )
    # Injection mode of the training anomalies.
    train_inject_mode = spec.get('inject_mode') or 'spike'
    f1_metric = spec.get('f1_metric', 'composite')  # see notes for the metric-convention tradeoffs
    fitness_metric = spec.get('fitness_metric', 'f1')  # GA's selection objective; see notes
    fitness_kwargs = {}
    if fitness_metric != 'f1':
        from loguru import logger
        if spec.get('fit_beta') is not None:
            fitness_kwargs['beta'] = float(spec['fit_beta'])
        if spec.get('fit_eta') is not None:
            fitness_kwargs['eta'] = float(spec['fit_eta'])
        if spec.get('fit_margin') is not None:
            fitness_kwargs['margin'] = float(spec['fit_margin'])
        if spec.get('fit_max_pairs') is not None:
            fitness_kwargs['max_pairs'] = int(spec['fit_max_pairs'])
        if spec.get('fit_max_breakpoints') is not None:
            fitness_kwargs['max_breakpoints'] = int(spec['fit_max_breakpoints'])
        if spec.get('fit_vus_stride') is not None:
            fitness_kwargs['vus_stride'] = int(spec['fit_vus_stride'])
        if fitness_metric in ('range_pr_auc', 'vus_pr'):
            # Same ACF period estimate and range buffer as the CMA-ES path.
            if spec.get('fit_buffer'):
                fitness_kwargs['buffer'] = int(spec['fit_buffer'])
            else:
                from cma_es.fitness import estimate_buffer_length
                try:
                    train_series = np.asarray(
                        train_data.entities[0].Y, dtype=np.float64)
                    fitness_kwargs['buffer'] = estimate_buffer_length(train_series)
                    logger.info(
                        f"[GA-Ens] Range-fitness buffer from ACF dominant "
                        f"period: {fitness_kwargs['buffer']}")
                except Exception as exc:
                    logger.warning(f"[GA-Ens] Could not estimate ACF buffer "
                                   f"({exc}); range fitness will use its "
                                   f"series-length fallback.")
        elif spec.get('fit_buffer'):
            fitness_kwargs['buffer'] = int(spec['fit_buffer'])

    write_status(
        run_dir,
        phase=f'[gen 0/{generations}] optimising {dataset}/{entity} on train (see run.log)',
    )
    t0 = time.time()

    from ga_rf.telemetry import GATelemetryRecorder
    recorder = GATelemetryRecorder(stream_path=spec.get('_stream_path'))

    def _on_generation(gen, total_gens, best_fitness_so_far):
        write_status(
            run_dir,
            phase=(f'[gen {gen}/{total_gens}] optimising {dataset}/{entity} on train '
                   f'— best fitness so far={best_fitness_so_far:.4f}'),
        )

    extra = {}
    (best_ensemble, test_f1, test_pr_auc, test_fitness,
     _individual_predictions_test, base_model_predictions_train,
     base_model_predictions_test, y_true_train_final, y_true_test_final,
     _meta_model_type) = genetic_algorithm(
        dataset, entity, train_data, real_test_data, loaded, trained,
        meta_model_type=meta_model_type,
        population_size=population_size, generations=generations,
        mutation_rate=mutation_rate, f1_metric=f1_metric,
        fitness_metric=fitness_metric, fitness_kwargs=fitness_kwargs,
        on_generation=_on_generation, extra_out=extra,
        seed=seed, train_inject_rate_multiplier=train_inject_rate_multiplier,
        train_inject_mode=train_inject_mode, val_fraction=val_fraction,
        telemetry=recorder,
        threshold_policy=spec.get('threshold_policy', 'pot_clean'),
    )
    elapsed = time.time() - t0
    best_ensemble = sorted(best_ensemble) if best_ensemble else []
    train_f1, train_pr_auc, train_fitness = extra['train_f1'], extra['train_pr_auc'], extra['train_fitness']
    used_val_fitness = bool(extra.get('used_val_fitness', False))
    y_scores_test = extra['y_scores_test']

    # Test VUS, computed as in the CMA-ES path (evaluation only).
    vus, vus_window = None, None
    if spec.get('eval_vus', True):
        from loguru import logger
        try:
            from cma_es.fitness import _minmax, estimate_buffer_length
            from shared.metrics import get_range_vus_roc
            test_series = np.asarray(real_test_data.entities[0].Y, dtype=np.float64)
            vus_window = estimate_buffer_length(test_series)
            vus = get_range_vus_roc(_minmax(y_scores_test), y_true_test_final, vus_window)
        except Exception as exc:
            logger.warning(f"[GA-Ens] VUS evaluation failed: {exc}")

    # Rank correlation as for CMA-ES and the baselines.
    from shared.metrics import bias_rank_correlation
    bias_rho, bias_pval = bias_rank_correlation(
        base_model_predictions_train, y_true_train_final,
        base_model_predictions_test, y_true_test_final)

    # Store the fitted meta-model, so the fusion can be inspected later.
    meta_model_path = None
    if extra.get('fitted_meta_model') is not None:
        import joblib
        meta_model_path = os.path.join(run_dir, 'fitted_meta_model.joblib')
        joblib.dump(extra['fitted_meta_model'], meta_model_path)

    result = {
        # best_f1 = headline threshold-policy transfer F1; test_f1_oracle = upper bound.
        'best_f1': round(float(test_f1), 4),
        'threshold_policy': extra.get('threshold_policy', 'pot_clean'),
        'test_f1_oracle': round(float(extra.get('test_f1_oracle', test_f1)), 4),
        'test_f1_transfer': round(float(extra.get('test_f1_transfer', test_f1)), 4),  # composite-F1-on-train, contaminated
        'test_f1_transfer_pot_clean': round(float(extra['test_f1_transfer_pot_clean']), 4)
            if 'test_f1_transfer_pot_clean' in extra else None,
        'test_f1_transfer_3sigma_clean': round(float(extra['test_f1_transfer_3sigma_clean']), 4)
            if 'test_f1_transfer_3sigma_clean' in extra else None,
        'frozen_threshold_pot': extra.get('frozen_threshold_pot'),
        'frozen_threshold_3sigma': extra.get('frozen_threshold_3sigma'),
        'pot_fit_info': extra.get('pot_fit_info'),
        'bias_rank_correlation': bias_rho, 'bias_rank_correlation_pval': bias_pval,
        'train_threshold_composite': extra.get('train_threshold_composite'),
        'test_pr_auc': round(float(test_pr_auc), 4),
        'train_f1': round(float(train_f1), 4),
        'train_pr_auc': round(float(train_pr_auc), 4),
        'ensemble': best_ensemble,
        'meta_model_type': meta_model_type,
        'meta_model_path': meta_model_path,
        'population_size': population_size,
        'generations': generations,
        'mutation_rate': mutation_rate,
        'seed': seed,
        'inject_rate_multiplier': train_inject_rate_multiplier,
        'inject_mode': train_inject_mode,
        'f1_metric': f1_metric,
        'fitness_metric': fitness_metric,
        'fitness_params': fitness_kwargs,
        'train_fitness': round(float(train_fitness), 4),
        'test_fitness': round(float(test_fitness), 4),
        'wall_time_s': round(elapsed, 2),
        'vus': vus, 'vus_window': vus_window,
        # 0/1 membership of the chosen subset
        'weights': {name: (1.0 if name in best_ensemble else 0.0) for name in loaded},
        'leaks_test_labels': False,
        'use_val_threshold': bool(val_fraction is not None),
        'val_fraction': val_fraction,
        'used_val_fitness': used_val_fitness,
        'protocol_note': (
            (
                "Ensemble selection scored on a held-out validation fold "
                f"(val_fraction={val_fraction}, carved from train via "
                "split_train_validation) — the meta-model is fit on the "
                "remaining train rows every generation but never scored on "
                "them, to avoid an unregularized RF/GBM meta-model saturating "
                "an in-sample fitness landscape."
            ) if used_val_fitness else (
                "Ensemble selection scored directly on train (real or injected "
                "labels, scored on the same data the meta-model was fit on) — "
                "mirrors CMA-ES's own fitness loop, which has no held-out slice "
                "for its Table-4.2 configs either."
            )
        ) + (
            " Test is never touched during selection. best_f1 is composite F1 "
            "at the final train-fit threshold applied to test (same convention "
            "as CMA-ES); test_f1_oracle is an upper bound only."
        ),
    }
    if used_val_fitness:
        result['val_f1'] = round(float(extra.get('val_f1', train_f1)), 4)
        result['val_pr_auc'] = round(float(extra.get('val_pr_auc', train_pr_auc)), 4)
        result['val_fitness'] = round(float(extra.get('val_fitness', train_fitness)), 4)

    # Per-generation search telemetry, same file layout as CMA-ES.
    from loguru import logger
    try:
        out_dir = os.path.join(run_dir, 'telemetry', str(dataset), str(entity))
        os.makedirs(out_dir, exist_ok=True)
        prefix = os.path.join(out_dir, f"ga_{meta_model_type}_{fitness_metric}_seed{seed}")
        npz_path, json_path = recorder.save(
            prefix,
            extra_summary={**spec, **result},
            extra_arrays={
                'y_true_train': np.asarray(y_true_train_final, dtype=np.int8),
                'base_model_predictions_train': np.asarray(base_model_predictions_train, dtype=np.float32),
                'y_true_test': np.asarray(y_true_test_final, dtype=np.int8),
                'y_scores_test': np.asarray(y_scores_test, dtype=np.float32),
                'base_model_predictions_test': np.asarray(base_model_predictions_test, dtype=np.float32),
            },
        )
        logger.info(f"[GA-Ens] Telemetry written: {npz_path} + {json_path}")
    except Exception as exc:
        logger.warning(f"[GA-Ens] Telemetry write failed: {exc}")

    return result


def run_ga_baseline(run_dir, spec):
    write_status(run_dir, phase='done', results=run_ga_baseline_result(run_dir, spec))


def run_naive_baseline_result(run_dir, spec):
    """Naive ensemble-weight baselines (cma_es.baselines): comparison floors
    for CMA-ES's dataset mode, same data/model loading protocol as
    run_dataset_result."""
    from copy import deepcopy
    from loguru import logger
    from naive_baseline.baselines import (
        BASELINE_TYPES, linear_baseline, evaluate_weights,
    )
    from ga_rf.ensemble_ga import (
        evaluate_individual_models, evaluate_model_consistently,
    )
    from cma_es.train_injection import inject_train_proxy_anomalies

    dataset, entity, train_data, test_data, loaded, trained = \
        load_dataset_and_models(run_dir, spec)
    M = len(loaded)

    baseline_type = spec.get('baseline_type', 'uniform')
    if baseline_type not in BASELINE_TYPES:
        raise ValueError(f"baseline_type must be one of {BASELINE_TYPES}, got {baseline_type!r}")

    write_status(run_dir, phase='collecting score matrices')
    individual_predictions, _, _, _ = evaluate_individual_models(
        loaded, test_data, trained, compute_range_metrics=False, dataset=dataset)

    # A single-class training split (e.g. SKAB) gives every detector a train F1
    # of 0. Inject proxy anomalies into a copy of the training data (never the
    # test data) and re-score it without retraining, as cma_es/ensemble.py does.
    inject_info = None
    train_labels = np.asarray(train_data.entities[0].labels).ravel()
    # Clean training data before injection, used by threshold_policy
    # 'pot_clean' and '3sigma_clean'.
    clean_train_data = deepcopy(train_data)
    if len(np.unique(train_labels)) < 2:
        test_labels = np.asarray(test_data.entities[0].labels).ravel()
        anomaly_rate_test = float(np.mean(test_labels > 0))
        train_inject_mode = spec.get('inject_mode') or 'spike'
        logger.warning(
            "[naive-baseline] Single class in train labels — injecting "
            f"synthetic train-proxy anomalies (test anchor rate={anomaly_rate_test:.4f})."
        )
        train_data, inject_info = inject_train_proxy_anomalies(
            train_data, anomaly_rate_test,
            rate_multiplier=float(spec.get('inject_rate_multiplier', 1.0)),
            seed=int(spec.get('seed', 42)),
            mode=train_inject_mode,
        )
        logger.info(f"[naive-baseline] Train-proxy injection: {inject_info}")

    y_true_train, base_model_predictions_train, _, _ = evaluate_model_consistently(
        train_data, trained, loaded, is_ensemble=True, dataset=dataset)

    missing = [name for name in loaded if name not in individual_predictions]
    if missing:
        raise RuntimeError(
            f"Detectors {missing} produced no test predictions; the score "
            f"matrix would misalign with the detector list.")
    y_true_test, test_cols = None, []
    for name in loaded:
        yt, ys = individual_predictions[name]
        test_cols.append(ys)
        if y_true_test is None:
            y_true_test = yt
    base_model_predictions_test = np.array(test_cols).T

    def _clean(X):
        return np.nan_to_num(np.array(X, dtype=np.float64), nan=0.0, posinf=1.0, neginf=0.0)
    base_model_predictions_train = _clean(base_model_predictions_train)
    base_model_predictions_test = _clean(base_model_predictions_test)

    # A detector that fails during scoring would shift the score columns.
    if base_model_predictions_train.ndim != 2 or base_model_predictions_train.shape[1] != M:
        raise RuntimeError(
            f"[naive-baseline] Train score matrix has shape "
            f"{base_model_predictions_train.shape}, expected (N, {M}) for "
            f"algorithm_list={loaded}. A detector likely failed during "
            f"evaluate_model_consistently and was silently skipped.")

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

    base_model_predictions_clean_train = None
    if inject_info is not None:
        _, clean_train_scores_raw, _, _ = evaluate_model_consistently(
            clean_train_data, trained, loaded, is_ensemble=True, dataset=dataset)
        base_model_predictions_clean_train = _scale(_clean(clean_train_scores_raw))

    write_status(run_dir, phase=f'computing {baseline_type} baseline')
    t0 = time.time()
    extra = {}
    max_size = int(spec['max_size']) if spec.get('max_size') else None
    # best_single/greedy_forward: optional CMA-ES fitness as selection criterion
    score_fn = None
    selection_fitness = spec.get('fitness')
    if selection_fitness and baseline_type in ('best_single', 'greedy_forward'):
        from cma_es.fitness import make_fitness, estimate_buffer_length
        fit_kw = {}
        if selection_fitness in ('range_pr_auc', 'vus_pr'):
            if spec.get('fit_buffer'):
                fit_kw['buffer'] = int(spec['fit_buffer'])
            else:
                try:
                    train_series = np.asarray(
                        train_data.entities[0].Y, dtype=np.float64)
                    fit_kw['buffer'] = estimate_buffer_length(train_series)
                except Exception as exc:
                    logger.warning(f"[naive-baseline] Could not estimate ACF buffer "
                                   f"({exc}); range fitness will use its "
                                   f"series-length fallback.")
        score_fn = make_fitness(selection_fitness, **fit_kw)
        extra['selection_fitness'] = selection_fitness
        extra['selection_fitness_params'] = fit_kw
    combinator, params, n_evals, dispatch_extra = linear_baseline(
        baseline_type, base_model_predictions_train, y_true_train, M,
        max_size=max_size, seed=int(spec.get('seed', 42)), score_fn=score_fn)
    if 'selected_index' in dispatch_extra:
        extra['selected_detector'] = loaded[dispatch_extra['selected_index']]
    if 'selection_order' in dispatch_extra:
        extra['selection_order'] = [loaded[i] for i in dispatch_extra['selection_order']]
        extra['ensemble_size'] = len(dispatch_extra['selection_order'])
    elapsed = time.time() - t0

    write_status(run_dir, phase='evaluating on held-out test')
    test_series = None
    eval_vus = bool(spec.get('eval_vus', True))
    if eval_vus:
        test_series = np.asarray(test_data.entities[0].Y, dtype=np.float64)
    metrics = evaluate_weights(
        combinator, params, base_model_predictions_train, y_true_train,
        base_model_predictions_test, y_true_test, eval_vus=eval_vus, test_series=test_series,
        S_clean_train=base_model_predictions_clean_train,
        S_clean_train_labels=(train_labels if base_model_predictions_clean_train is not None else None),
        threshold_policy=spec.get('threshold_policy', 'pot_clean'),
    )

    weight_dict = {loaded[i]: round(float(params['w'][i]), 4) for i in range(M)}

    # Peak RSS of the process (one reading; baselines have no generations).
    import resource
    peak_rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024.0

    return {
        'baseline_type': baseline_type,
        'peak_rss_mb': round(peak_rss_mb, 2),
        # best_f1 = headline threshold-policy transfer F1, same convention as CMA-ES/GA-Ens.
        'best_f1': round(float(metrics['best_f1']), 4),
        'threshold_policy': metrics['threshold_policy'],
        'test_pr_auc': round(float(metrics['test_pr_auc']), 4),
        'train_f1': round(metrics['train_f1'], 4),
        'test_f1_oracle': round(metrics['test_f1_oracle'], 4),  # upper bound
        'test_f1_composite_oracle': round(metrics['test_f1_composite_oracle'], 4),  # upper bound
        'test_f1_transfer': round(metrics['test_f1_transfer'], 4),  # composite-F1-on-train, contaminated
        'test_f1_transfer_pot_clean': round(metrics['test_f1_transfer_pot_clean'], 4),
        'test_f1_transfer_3sigma_clean': round(metrics['test_f1_transfer_3sigma_clean'], 4),
        'frozen_threshold_pot': metrics['frozen_threshold_pot'],
        'frozen_threshold_3sigma': metrics['frozen_threshold_3sigma'],
        'pot_fit_info': metrics['pot_fit_info'],
        'bias_rank_correlation': metrics['bias_rank_correlation'],
        'bias_rank_correlation_pval': metrics['bias_rank_correlation_pval'],
        'vus': metrics['vus'], 'vus_window': metrics['vus_window'],
        'n_evals': n_evals,
        'wall_time_s': round(elapsed, 2),
        'weights': weight_dict,
        'train_injection': inject_info,
        **extra,
    }


def run_naive_baseline(run_dir, spec):
    write_status(run_dir, phase='done', results=run_naive_baseline_result(run_dir, spec))


def discover_entities(spec):
    """Entities for spec['dataset'] with data AND at least one requested
    (or any) trained detector. Checks the models directory directly rather
    than listing the detectors that are trained for the entity."""
    import entities as entity_discovery
    from shared.utils.utils import get_args_from_cmdline

    dataset = spec['dataset']
    requested = set(spec.get('model_instances') or [])

    # known_entities() parses the command line too, so it must run inside this window.
    argv_backup, sys.argv = sys.argv, sys.argv[:1]
    try:
        args = get_args_from_cmdline()
        models_root = spec.get('trained_model_path') or args['trained_model_path']
        if spec.get('proxy_holdout'):
            from experiments.proxy_holdout_split import holdout_models_root
            models_root = holdout_models_root(models_root)
        entities = entity_discovery.known_entities(dataset)
    finally:
        sys.argv = argv_backup

    usable = []
    for entity in entities:
        models_dir = os.path.join(models_root, dataset, entity)
        if not os.path.isdir(models_dir):
            continue
        available = {f[:-4] for f in os.listdir(models_dir) if f.endswith('.pth')}
        pool = (available & requested) if requested else available
        if pool:
            usable.append(entity)
    return usable


def run_all_entities(run_dir, spec, single_result_fn, mode_label):
    """Run single_result_fn once per entity discovered for spec['dataset']
    and aggregate -- mirroring the paper's per-dataset tables (mean F1±σ).
    Failures on individual entities are recorded and skipped, not fatal to
    the batch. spec['n_parallel'] runs entities concurrently via
    ProcessPoolExecutor.
    """
    dataset = spec['dataset']
    entities = discover_entities(spec)
    if not entities:
        raise RuntimeError(
            f"No entities with trained models found for dataset={dataset} "
            f"(instances requested: {spec.get('model_instances') or 'any'})"
        )
    streams_dir = os.path.join(run_dir, 'streams')
    os.makedirs(streams_dir, exist_ok=True)

    n_parallel = max(1, int(spec.get('n_parallel', 1) or 1))

    def make_entity_spec(entity):
        entity_spec = dict(spec)
        entity_spec['entity'] = entity
        entity_spec['_stream_path'] = os.path.join(streams_dir, f"{entity}.json")
        return entity_spec

    per_entity, failed = [], []
    t0 = time.time()
    if n_parallel <= 1:
        for i, entity in enumerate(entities):
            write_status(
                run_dir,
                phase=f"[{i + 1}/{len(entities)}] {dataset}/{entity} ({mode_label})",
                batch_progress={'done': i, 'total': len(entities),
                                'current_entity': entity,
                                'per_entity': per_entity, 'failed_entities': failed},
            )
            try:
                r = single_result_fn(run_dir, make_entity_spec(entity))
                r['entity'] = entity
                per_entity.append(r)
            except Exception as exc:
                failed.append({'entity': entity, 'error': str(exc)})
    else:
        write_status(
            run_dir,
            phase=f"[0/{len(entities)}] {dataset} ({mode_label}, {n_parallel}x parallel)",
            batch_progress={'done': 0, 'total': len(entities),
                            'current_entity': None,
                            'per_entity': per_entity, 'failed_entities': failed},
        )
        with ProcessPoolExecutor(max_workers=n_parallel, initializer=_limit_worker_threads) as pool:
            futures = {
                pool.submit(single_result_fn, run_dir, make_entity_spec(entity)): entity
                for entity in entities
            }
            done = 0
            for future in as_completed(futures):
                entity = futures[future]
                done += 1
                try:
                    r = future.result()
                    r['entity'] = entity
                    per_entity.append(r)
                except Exception as exc:
                    failed.append({'entity': entity, 'error': str(exc)})
                write_status(
                    run_dir,
                    phase=f"[{done}/{len(entities)}] {dataset} ({mode_label}, {n_parallel}x parallel)",
                    batch_progress={'done': done, 'total': len(entities),
                                    'current_entity': entity,
                                    'per_entity': per_entity, 'failed_entities': failed},
                )
    elapsed = time.time() - t0

    if not per_entity:
        raise RuntimeError(
            f"All {len(entities)} entities failed for dataset={dataset}; "
            f"first error: {failed[0]['error'] if failed else 'unknown'}"
        )

    f1s = [r['best_f1'] for r in per_entity]
    prs = [r['test_pr_auc'] for r in per_entity]
    write_status(
        run_dir, phase='done',
        results={
            'batch': True,
            'mode': mode_label,
            'dataset': dataset,
            'n_entities': len(entities),
            'n_success': len(per_entity),
            'n_failed': len(failed),
            'failed_entities': failed,
            'f1_mean': round(float(np.mean(f1s)), 4),
            'f1_std': round(float(np.std(f1s)), 4),
            'pr_auc_mean': round(float(np.mean(prs)), 4),
            'pr_auc_std': round(float(np.std(prs)), 4),
            'aggregates': aggregate_metrics(per_entity),
            'wall_time_s': round(elapsed, 2),
            'per_entity': per_entity,
        },
    )


# Metrics averaged over entities for batch runs ('vus.VUS_PR' reads the
# nested VUS dict).
AGGREGATE_KEYS = (
    'best_f1', 'test_pr_auc', 'test_f1_oracle', 'train_f1', 'train_f1_adjusted',
    'test_f1_composite_oracle', 'test_f1_transfer',
    'bias_rank_correlation', 'bias_rank_correlation_pval',
    'val_f1', 'val_pr_auc', 'val_fitness', 'test_fitness',
    'vus.VUS_PR', 'vus.VUS_ROC',
    'vus.R_AUC_PR', 'vus.R_AUC_ROC', 'n_generations', 'n_evals',
    'wall_time_s', 'support_final', 'onehot_rate_last_gen', 'cond_final',
    'anomaly_rate_train', 'anomaly_rate_test',
    'peak_rss_mb', 'mem_rss_mb_last_gen', 'model_load_wall_time_s',
    'scoring_wall_time_s', 'optimisation_wall_time_s', 'evaluation_wall_time_s',
    'total_wall_time_s',
    'flat_generations', 'flat_generation_fraction', 'mean_unique_fitness_ratio',
    'mean_top_tie_fraction', 'mean_fitness_entropy', 'max_stall_streak',
    'max_best_repeat_run',
)


def aggregate_metrics(per_entity):
    """Mean/std/min/max per metric over the entities where it exists —
    paper-style per-dataset reporting for every recorded number, not just F1."""
    out = {}
    for key in AGGREGATE_KEYS:
        vals = []
        for row in per_entity:
            v = row
            for part in key.split('.'):
                v = v.get(part) if isinstance(v, dict) else None
                if v is None:
                    break
            if isinstance(v, (int, float)) and np.isfinite(v):
                vals.append(float(v))
        if vals:
            out[key] = {
                'mean': round(float(np.mean(vals)), 4),
                'std': round(float(np.std(vals)), 4),
                'min': round(float(np.min(vals)), 4),
                'max': round(float(np.max(vals)), 4),
                'n': len(vals),
            }
    return out


def run_train(run_dir, spec):
    """Train the detector pool for one entity or every entity discovered for
    a dataset (mode 'train'), driving the same train_detectors.py
    machinery the standalone CLI script uses. Entity discovery here is
    raw-data-based (list_entities), not trained-model-based
    (discover_entities), since the requested architectures may not be
    trained yet. spec: dataset, entity (single) or all_entities (bool),
    algorithm_list (defaults to train_detectors.ALGORITHM_LIST), overwrite
    (bool, default False), n_parallel (all_entities only).
    """
    import train_detectors

    dataset = spec['dataset']
    algorithm_list = spec.get('algorithm_list') or list(train_detectors.ALGORITHM_LIST)
    overwrite = bool(spec.get('overwrite', False))
    all_entities = bool(spec.get('all_entities'))

    cfg = train_detectors.base_config()

    if all_entities:
        entities = train_detectors.list_entities(dataset, cfg['dataset_path'])
        if not entities:
            raise RuntimeError(f"no entities found for dataset={dataset} under {cfg['dataset_path']}")
    else:
        entity = spec.get('entity')
        if not entity:
            raise ValueError("train mode needs 'entity' unless all_entities is set")
        entities = [str(entity)]

    n_parallel = max(1, int(spec.get('n_parallel', 1) or 1))
    write_status(
        run_dir,
        phase=f"[0/{len(entities)}] training {dataset} ({n_parallel}x parallel): {algorithm_list}",
        batch_progress={'done': 0, 'total': len(entities), 'current_entity': None,
                        'per_entity': [], 'failed_entities': []},
    )

    per_entity, failed = [], []
    t0 = time.time()
    if n_parallel <= 1:
        for i, entity in enumerate(entities):
            write_status(
                run_dir,
                phase=f"[{i + 1}/{len(entities)}] training {dataset}/{entity}",
                batch_progress={'done': i, 'total': len(entities), 'current_entity': entity,
                                'per_entity': per_entity, 'failed_entities': failed},
            )
            _, success, note = train_detectors.train_one(
                dataset, entity, cfg, algorithm_list=algorithm_list, overwrite=overwrite)
            if success:
                per_entity.append({'entity': entity, 'note': note})
            else:
                failed.append({'entity': entity, 'error': note})
    else:
        with ProcessPoolExecutor(max_workers=n_parallel, initializer=_limit_worker_threads) as pool:
            futures = {
                pool.submit(train_detectors.train_one, dataset, entity, cfg,
                           algorithm_list, overwrite): entity
                for entity in entities
            }
            done = 0
            for future in as_completed(futures):
                entity = futures[future]
                done += 1
                _, success, note = future.result()
                if success:
                    per_entity.append({'entity': entity, 'note': note})
                else:
                    failed.append({'entity': entity, 'error': note})
                write_status(
                    run_dir,
                    phase=f"[{done}/{len(entities)}] training {dataset} ({n_parallel}x parallel)",
                    batch_progress={'done': done, 'total': len(entities), 'current_entity': entity,
                                    'per_entity': per_entity, 'failed_entities': failed},
                )
    elapsed = time.time() - t0

    write_status(
        run_dir, phase='done',
        results={
            'mode': 'train',
            'dataset': dataset,
            'algorithm_list': algorithm_list,
            'overwrite': overwrite,
            'n_entities': len(entities),
            'n_success': len(per_entity),
            'n_failed': len(failed),
            'per_entity': per_entity,
            'failed_entities': failed,
            'wall_time_s': round(elapsed, 2),
        },
    )


def main():
    run_dir = sys.argv[1]
    with open(os.path.join(run_dir, 'spec.json'), encoding='utf-8') as f:
        spec = json.load(f)
    write_status(run_dir, phase='starting', pid=os.getpid(),
                 started_at=time.time(), spec=spec)
    try:
        mode = spec.get('mode', 'synthetic')
        all_entities = bool(spec.get('all_entities')) and mode in ('dataset', 'ga_baseline', 'naive_baseline')
        if mode == 'synthetic':
            run_synthetic(run_dir, spec)
        elif mode == 'train':
            run_train(run_dir, spec)
        elif all_entities and mode == 'ga_baseline':
            run_all_entities(run_dir, spec, run_ga_baseline_result, 'ga_baseline')
        elif all_entities and mode == 'naive_baseline':
            run_all_entities(run_dir, spec, run_naive_baseline_result, 'naive_baseline')
        elif all_entities:
            run_all_entities(run_dir, spec, run_dataset_result, 'dataset')
        elif mode == 'ga_baseline':
            run_ga_baseline(run_dir, spec)
        elif mode == 'naive_baseline':
            run_naive_baseline(run_dir, spec)
        else:
            run_dataset(run_dir, spec)
        write_status(run_dir, finished_at=time.time())
    except Exception as exc:
        write_status(run_dir, phase='failed', error=str(exc),
                     traceback=traceback.format_exc(), finished_at=time.time())
        raise


if __name__ == '__main__':
    main()
