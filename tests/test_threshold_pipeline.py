"""Config B (threshold) gate mechanism -- cmaes_ensemble pipeline plumbing.

Val-fold wiring, tau_bound_extend, and the concluded tau_bound_percentile
default surviving the full pipeline path -- not just the numerical core
tests/test_threshold_gate.py already covers.

Real detector inference (evaluate_individual_models/evaluate_model_consistently,
which dispatch to PyOD/torch model objects) is monkeypatched out with a
deterministic synthetic score generator attached directly to each Dataset --
this file is about cmaes_ensemble's OWN wiring (val split handling,
telemetry, tau_bound_extend passthrough), not detector inference.

Run (from the repo root):  python -m tests.test_threshold_pipeline
"""
import json
import os
import sys
import tempfile

import numpy as np

import cma_es.ensemble as ensemble_mod
from cma_es.ensemble import cmaes_ensemble
from shared.datasets.dataset import Dataset, Entity

_FAILURES = []


def check(section_name, name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        _FAILURES.append(f"{section_name}: {name} {detail}")


def section(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


# ---------------------------------------------------------------------------
# Synthetic Dataset/Entity + a stand-in for detector inference: scores are
# stashed directly on the Dataset object, and the two ga_rf.ensemble_ga
# entrypoints cmaes_ensemble calls are monkeypatched to read them back --
# no real trained models or dataset files involved.
# ---------------------------------------------------------------------------

def _make_entity(rng, n_time, anomaly_rate=0.1):
    Y = rng.normal(size=(1, n_time))
    labels = np.zeros((1, n_time))
    step = max(2, int(round(1.0 / anomaly_rate)))
    labels[0, ::step] = 1.0  # deterministic multi-class labels, no injection needed
    return Entity(Y=Y, labels=labels, name="synthetic")


def _make_dataset(rng, n_time, name, algorithm_list, signal_strength=3.0):
    entity = _make_entity(rng, n_time)
    ds = Dataset(entities=[entity], name=name)
    labels = entity.labels.ravel()
    M = len(algorithm_list)
    # Right-skewed synthetic scores (like real detector output); detector 0
    # is genuinely informative, the rest are noise.
    S = rng.exponential(scale=1.0, size=(len(labels), M))
    S[:, 0] += signal_strength * labels
    ds._fake_scores = S.astype(np.float64)
    ds._fake_labels = labels.astype(np.int64)
    return ds


def _fake_evaluate_individual_models(algorithm_list, test_data, trained_models,
                                      compute_range_metrics=True, dataset=None, use_cache=True):
    S, y = test_data._fake_scores, test_data._fake_labels
    predictions = {name: (y, S[:, i]) for i, name in enumerate(algorithm_list)}
    return predictions, [], [], []


def _fake_evaluate_model_consistently(data, trained_models, algorithm_list, is_ensemble=False,
                                      dataset=None, use_cache=True):
    return data._fake_labels, data._fake_scores, None, None


class _patched:
    """Context manager: monkeypatch cma_es.ensemble's module-level function
    references (which cmaes_ensemble resolves at call time), restore on exit."""

    def __init__(self, **replacements):
        self._replacements = replacements
        self._originals = {}

    def __enter__(self):
        for name, value in self._replacements.items():
            self._originals[name] = getattr(ensemble_mod, name)
            setattr(ensemble_mod, name, value)
        return self

    def __exit__(self, *exc):
        for name, value in self._originals.items():
            setattr(ensemble_mod, name, value)


# ---------------------------------------------------------------------------
# cmaes_ensemble end-to-end (Config B) via the synthetic harness above
# ---------------------------------------------------------------------------

def test_cmaes_ensemble_threshold_pipeline():
    section("cmaes_ensemble pipeline -- Config B wiring (val fold, telemetry, defaults)")
    rng = np.random.default_rng(21)
    M = 4
    algorithm_list = [f"det{i}" for i in range(M)]
    trained_models = {name: object() for name in algorithm_list}

    train_ds = _make_dataset(rng, 400, "train", algorithm_list)
    test_ds = _make_dataset(rng, 300, "test", algorithm_list)
    val_ds = _make_dataset(rng, 150, "val", algorithm_list)

    with _patched(evaluate_individual_models=_fake_evaluate_individual_models,
                  evaluate_model_consistently=_fake_evaluate_model_consistently):
        with tempfile.TemporaryDirectory() as tmp:
            result = cmaes_ensemble(
                'SYNTH', 'e0', train_ds, test_ds, algorithm_list, trained_models,
                val_data=val_ds, config='threshold', fitness='ap',
                maxiter=40, seed=7, eval_vus=True,
                telemetry_dir=tmp,
            )
            check("pipeline", "cmaes_ensemble returns the documented 10-tuple", len(result) == 10)
            best_weights, best_f1, best_pr_auc = result[0], result[1], result[2]
            check("pipeline", "best_weights_dict covers every detector",
                  set(best_weights) == set(algorithm_list))
            check("pipeline", "test_pr_auc is a finite float", np.isfinite(best_pr_auc))

            json_path = os.path.join(tmp, 'SYNTH', 'e0', 'threshold_ap_seed7.json')
            with open(json_path, encoding='utf-8') as f:
                summary = json.load(f)
            check("pipeline", "telemetry records the concluded tau_bound_percentile default",
                  summary['tau_bound_percentile'] == [15.0, 85.0])
            check("pipeline", "telemetry records bound_tau default True",
                  summary['bound_tau'] is True)
            check("pipeline", "val fold (already multi-class) is not flagged injected",
                  summary['val_injected'] is False)
            check("pipeline", "val_pr_auc populated when val_data is given",
                  summary['val_pr_auc'] is not None)
            check("pipeline", "val_vus_pr populated when val_data is given and eval_vus=True",
                  summary['val_vus_pr'] is not None)
            check("pipeline", "telemetry records learned tau thresholds for every detector",
                  summary.get('thresholds') is not None
                  and set(summary['thresholds']) == set(algorithm_list))


def test_thresholds_absent_for_linear_config():
    section("cmaes_ensemble -- 'thresholds' telemetry field is None outside Config B")
    rng = np.random.default_rng(23)
    M = 3
    algorithm_list = [f"det{i}" for i in range(M)]
    trained_models = {name: object() for name in algorithm_list}

    train_ds = _make_dataset(rng, 300, "train", algorithm_list)
    test_ds = _make_dataset(rng, 200, "test", algorithm_list)

    with _patched(evaluate_individual_models=_fake_evaluate_individual_models,
                  evaluate_model_consistently=_fake_evaluate_model_consistently):
        with tempfile.TemporaryDirectory() as tmp:
            cmaes_ensemble(
                'SYNTH', 'e2', train_ds, test_ds, algorithm_list, trained_models,
                config='linear', fitness='ap',
                maxiter=20, seed=5, eval_vus=False,
                telemetry_dir=tmp,
            )
            json_path = os.path.join(tmp, 'SYNTH', 'e2', 'linear_ap_seed5.json')
            with open(json_path, encoding='utf-8') as f:
                summary = json.load(f)
            check("pipeline", "linear config has no tau block -> thresholds is None",
                  summary.get('thresholds') is None)


def test_tau_bound_extend_wiring():
    section("cmaes_ensemble -- tau_bound_extend passthrough to make_config")
    rng = np.random.default_rng(22)
    M = 3
    algorithm_list = [f"det{i}" for i in range(M)]
    trained_models = {name: object() for name in algorithm_list}

    train_ds = _make_dataset(rng, 300, "train", algorithm_list)
    test_ds = _make_dataset(rng, 200, "test", algorithm_list)
    val_ds = _make_dataset(rng, 100, "val", algorithm_list)

    captured = {}
    real_optimize_ensemble = ensemble_mod.optimize_ensemble

    def spy_optimize_ensemble(*args, **kwargs):
        captured['tau_bound_scores'] = kwargs.get('tau_bound_scores')
        return real_optimize_ensemble(*args, **kwargs)

    with _patched(evaluate_individual_models=_fake_evaluate_individual_models,
                  evaluate_model_consistently=_fake_evaluate_model_consistently,
                  optimize_ensemble=spy_optimize_ensemble):
        cmaes_ensemble(
            'SYNTH', 'e1', train_ds, test_ds, algorithm_list, trained_models,
            val_data=val_ds, config='threshold', fitness='ap',
            maxiter=20, seed=3, eval_vus=False, telemetry_dir=None,
            tau_bound_extend=False,
        )
        check("pipeline", "tau_bound_extend=False -> tau_bound_scores is None",
              captured.get('tau_bound_scores') is None)

        cmaes_ensemble(
            'SYNTH', 'e1', train_ds, test_ds, algorithm_list, trained_models,
            val_data=val_ds, config='threshold', fitness='ap',
            maxiter=20, seed=3, eval_vus=False, telemetry_dir=None,
            tau_bound_extend=True,
        )
        tbs = captured.get('tau_bound_scores')
        check("pipeline", "tau_bound_extend=True -> tau_bound_scores is val's scaled score matrix",
              tbs is not None and tbs.shape[1] == M)


def main():
    test_cmaes_ensemble_threshold_pipeline()
    test_tau_bound_extend_wiring()
    test_thresholds_absent_for_linear_config()

    print(f"\n{'─' * 72}")
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} CHECK(S) FAILED:")
        for f in _FAILURES:
            print(f"   - {f}")
        sys.exit(1)
    print("✅ ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
