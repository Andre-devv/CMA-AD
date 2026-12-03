"""Regression tests for experiments/run_experiment.py's cmaes_kwargs --
the spec (JSON) -> cmaes_ensemble keyword-args translation. Pure dict-in/
dict-out logic, no dataset/model loading involved.

Checks that explicit `False`/`0`/`None` values in a spec are passed through
instead of falling back to the defaults (bound_tau, tau_bound_extend,
val_checkpoint, two_stage).

Run:  python -m tests.test_run_experiment
"""
import sys

from experiments.run_experiment import cmaes_kwargs

_FAILURES = []


def check(section_name, name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        _FAILURES.append(f"{section_name}: {name} {detail}")


def section(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


def _base_spec(**overrides):
    spec = {'config': 'threshold', 'fitness': 'ap'}
    spec.update(overrides)
    return spec


def test_cmaes_kwargs():
    section("cmaes_kwargs -- spec -> cmaes_ensemble kwarg translation")

    # --- unset threshold-gate params fall through to cmaes_ensemble's own
    # defaults -- must be ABSENT from kw, not present with some stand-in
    # value, or they'd silently override cmaes_ensemble's real default.
    kw = cmaes_kwargs(_base_spec())
    for key in ('bound_tau', 'tau_sigma_ratio', 'tau_bound_extend',
                'tau_bound_percentile', 'val_checkpoint', 'continuous'):
        check("kwargs", f"unset spec['{key}'] is absent from kw (defers to cmaes_ensemble)",
              key not in kw)
    check("kwargs", "maxiter defaults to 200", kw['maxiter'] == 200)

    # --- explicit False must survive, not be dropped by a truthy check ---
    kw = cmaes_kwargs(_base_spec(bound_tau=False))
    check("kwargs", "bound_tau=False survives (not dropped as falsy)",
          kw.get('bound_tau') is False)

    kw = cmaes_kwargs(_base_spec(bound_tau=True))
    check("kwargs", "bound_tau=True passes through", kw.get('bound_tau') is True)

    kw = cmaes_kwargs(_base_spec(tau_bound_extend=False))
    check("kwargs", "tau_bound_extend=False survives (not dropped as falsy)",
          kw.get('tau_bound_extend') is False)

    kw = cmaes_kwargs(_base_spec(tau_bound_extend=True))
    check("kwargs", "tau_bound_extend=True passes through",
          kw.get('tau_bound_extend') is True)

    kw = cmaes_kwargs(_base_spec(val_checkpoint=False))
    check("kwargs", "val_checkpoint=False survives (not dropped as falsy)",
          kw.get('val_checkpoint') is False)

    kw = cmaes_kwargs(_base_spec(continuous=False))
    check("kwargs", "continuous=False survives (not dropped as falsy)",
          kw.get('continuous') is False)

    kw = cmaes_kwargs(_base_spec(continuous=True))
    check("kwargs", "continuous=True passes through", kw.get('continuous') is True)

    # --- tau_sigma_ratio: numeric passthrough ------------------------------
    kw = cmaes_kwargs(_base_spec(tau_sigma_ratio=0.25))
    check("kwargs", "tau_sigma_ratio passes through as float",
          kw.get('tau_sigma_ratio') == 0.25)

    # --- tau_bound_percentile: [lo, hi] -> tuple; JSON null -> None
    # (min/max bound); absent -> not in kw.
    kw = cmaes_kwargs(_base_spec(tau_bound_percentile=[15, 85]))
    check("kwargs", "tau_bound_percentile=[15, 85] -> (15.0, 85.0)",
          kw.get('tau_bound_percentile') == (15.0, 85.0))

    kw = cmaes_kwargs(_base_spec(tau_bound_percentile=None))
    check("kwargs", "tau_bound_percentile=None (explicit JSON null) forces the pre-fix bound",
          'tau_bound_percentile' in kw and kw['tau_bound_percentile'] is None)

    kw = cmaes_kwargs(_base_spec())
    check("kwargs", "tau_bound_percentile omitted entirely -> not in kw",
          'tau_bound_percentile' not in kw)

    # --- maxiter override ---------------------------------------------------
    kw = cmaes_kwargs(_base_spec(maxiter=800))
    check("kwargs", "maxiter override respected", kw['maxiter'] == 800)


def main():
    test_cmaes_kwargs()

    print(f"\n{'─' * 72}")
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} CHECK(S) FAILED:")
        for f in _FAILURES:
            print(f"   - {f}")
        sys.exit(1)
    print("✅ ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
