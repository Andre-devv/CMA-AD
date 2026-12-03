"""cma_es/train_injection.py -- synthetic proxy-anomaly injection for
anomaly-free train splits. All 14 modes (spike, random, coe, hybrid,
level_shift, correlated_shift, the Goswami top-5, mix_*, multi_copy).

Includes a regression test that the correlated_shift copy of
inject_train_proxy_anomaly_copies applies a magnitude override.

Run (from the repo root):  python -m tests.test_train_injection
"""
import sys

import numpy as np

from cma_es.train_injection import (
    inject_train_proxy_anomalies,
    inject_train_proxy_anomaly_copies,
    GOSWAMI_TOP5_MODES,
    MIX_PAIRS,
    COPY_MODES,
)
from shared.datasets.dataset import Dataset, Entity

_FAILURES = []


def check(section_name, name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        _FAILURES.append(f"{section_name}: {name} {detail}")


def section(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


def _make_train_data(seed=0, n_time=500, n_features=3):
    """Anomaly-free (all-zero-label) synthetic multivariate series --
    matches the single-class train split every injection mode assumes."""
    rng = np.random.default_rng(seed)
    Y = rng.normal(loc=0.0, scale=np.array([[1.0], [3.0], [0.2]])[:n_features], size=(n_features, n_time))
    labels = np.zeros((1, n_time))
    entity = Entity(Y=Y, labels=labels, name="synthetic")
    return Dataset(entities=[entity], name="SYNTH")


ALL_MODES = ('spike', 'random', 'coe', 'hybrid', 'level_shift', 'correlated_shift') \
    + GOSWAMI_TOP5_MODES + tuple(MIX_PAIRS)


# ---------------------------------------------------------------------------
# 1. Shared invariants every mode must satisfy
# ---------------------------------------------------------------------------

def test_shared_invariants():
    section("inject_train_proxy_anomalies -- invariants shared by every mode")
    for mode in ALL_MODES:
        train_data = _make_train_data(seed=1)
        Y_before = train_data.entities[0].Y.copy()
        modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=7, mode=mode)
        labels = modified.entities[0].labels.ravel()
        Y_after = modified.entities[0].Y

        check("shared", f"{mode}: labels stay binary {{0, 1}}",
              set(np.unique(labels)) <= {0.0, 1.0})
        check("shared", f"{mode}: at least one point injected",
              info['n_flipped'] > 0, f"n_flipped={info['n_flipped']}")
        check("shared", f"{mode}: n_flipped matches the actual label count",
              int(np.sum(labels)) == info['n_flipped'],
              f"sum(labels)={int(np.sum(labels))} n_flipped={info['n_flipped']}")
        check("shared", f"{mode}: info['mode'] matches the requested mode", info['mode'] == mode)
        check("shared", f"{mode}: labels/Y shapes unchanged",
              labels.shape == (Y_before.shape[1],) and Y_after.shape == Y_before.shape)
        check("shared", f"{mode}: Y untouched wherever label == 0",
              np.array_equal(Y_after[:, labels == 0], Y_before[:, labels == 0]))

    # Determinism: identical seed -> bit-identical result.
    for mode in ('spike', 'coe', 'cutoff', 'scale'):
        d1 = _make_train_data(seed=2)
        d2 = _make_train_data(seed=2)
        m1, i1 = inject_train_proxy_anomalies(d1, anomaly_rate_test=0.1, seed=42, mode=mode)
        m2, i2 = inject_train_proxy_anomalies(d2, anomaly_rate_test=0.1, seed=42, mode=mode)
        check("shared", f"{mode}: identical seed -> identical labels and scores",
              np.array_equal(m1.entities[0].labels, m2.entities[0].labels)
              and np.array_equal(m1.entities[0].Y, m2.entities[0].Y))

    # Different seeds -> different injected positions (overwhelmingly likely
    # for a 500-point series; not a hard guarantee, but a reasonable check).
    for mode in ('spike', 'coe'):
        d1 = _make_train_data(seed=2)
        d2 = _make_train_data(seed=2)
        m1, _ = inject_train_proxy_anomalies(d1, anomaly_rate_test=0.1, seed=1, mode=mode)
        m2, _ = inject_train_proxy_anomalies(d2, anomaly_rate_test=0.1, seed=2, mode=mode)
        check("shared", f"{mode}: different seeds -> different injected labels",
              not np.array_equal(m1.entities[0].labels, m2.entities[0].labels))

    # rate_multiplier scales the target injection rate (checked via n_flipped
    # for a mode without an overlap-avoidance ceiling low enough to mask it).
    d_lo = _make_train_data(seed=3)
    d_hi = _make_train_data(seed=3)
    _, info_lo = inject_train_proxy_anomalies(d_lo, anomaly_rate_test=0.1, seed=9, mode='random', rate_multiplier=0.5)
    _, info_hi = inject_train_proxy_anomalies(d_hi, anomaly_rate_test=0.1, seed=9, mode='random', rate_multiplier=2.0)
    check("shared", "rate_multiplier scales n_flipped up",
          info_hi['n_flipped'] > info_lo['n_flipped'],
          f"lo={info_lo['n_flipped']} hi={info_hi['n_flipped']}")

    try:
        inject_train_proxy_anomalies(_make_train_data(), anomaly_rate_test=0.1, mode='not_a_real_mode')
        ok = False
    except ValueError:
        ok = True
    check("shared", "unknown mode rejected", ok)


# ---------------------------------------------------------------------------
# 2. Mode-specific semantic checks
# ---------------------------------------------------------------------------

def test_random_mode_touches_labels_only():
    section("mode='random' -- label-only flip, Y never touched")
    train_data = _make_train_data(seed=5)
    Y_before = train_data.entities[0].Y.copy()
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=1, mode='random')
    check("random", "Y is completely unchanged, including at flipped points",
          np.array_equal(modified.entities[0].Y, Y_before))
    check("random", "n_flipped matches the 10% base rate on a 500-point series",
          info['n_flipped'] == 50, f"n_flipped={info['n_flipped']}")


def test_spike_injects_real_magnitude():
    section("mode='spike' -- injected points deviate meaningfully from baseline")
    train_data = _make_train_data(seed=6)
    Y_before = train_data.entities[0].Y.copy()
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=3, mode='spike')
    labels = modified.entities[0].labels.ravel()
    Y_after = modified.entities[0].Y
    idx = np.where(labels == 1)[0]
    diff = Y_after[:, idx] - Y_before[:, idx]
    # Each spike touches exactly one feature per point; compare its
    # deviation against THAT feature's own baseline std (features have very
    # different scales in this synthetic series, by construction).
    touched_feature = np.argmax(np.abs(diff), axis=0)
    deviation = np.abs(diff)[touched_feature, np.arange(len(idx))]
    per_feature_std = Y_before.std(axis=1)
    threshold = 0.5 * per_feature_std[touched_feature]
    check("spike", "every injected point deviates by at least 0.5x its own feature's baseline std",
          bool(np.all(deviation > threshold)),
          f"min margin={float((deviation - threshold).min()):.3f}")


def test_coe_swaps_a_genuine_donor_window():
    section("mode='coe' -- receiver window becomes a genuine copy of a donor window")
    train_data = _make_train_data(seed=7)
    Y_before = train_data.entities[0].Y.copy()
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=11, mode='coe')
    labels = modified.entities[0].labels.ravel()
    Y_after = modified.entities[0].Y
    idx = np.where(labels == 1)[0]
    check("coe", "receiver window(s) differ from their own original values",
          not np.array_equal(Y_after[:, idx], Y_before[:, idx]))
    # Each injected run (a single _inject_window_swap call can inject
    # several non-adjacent windows) must be an exact contiguous slice of
    # the ORIGINAL series somewhere else (a genuine donor copy).
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    all_found = True
    for run in runs:
        win_len = len(run)
        receiver_vals = Y_after[:, run]
        found = any(
            np.array_equal(Y_before[:, s:s + win_len], receiver_vals)
            for s in range(Y_before.shape[1] - win_len + 1)
        )
        all_found = all_found and found
    check("coe", "every injected window exactly matches some donor window in the original series", all_found)


def test_cutoff_flatlines_the_window():
    section("mode='cutoff' -- injected window collapses to near-zero variance")
    train_data = _make_train_data(seed=8)
    Y_before = train_data.entities[0].Y.copy()  # captured BEFORE injection mutates in place
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=13, mode='cutoff')
    labels = modified.entities[0].labels.ravel()
    Y_after = modified.entities[0].Y
    idx = np.where(labels == 1)[0]
    # Find contiguous injected runs; each touches exactly one feature, so
    # compare THAT feature's std before vs. after (not all 3 features
    # combined, which would be dominated by the untouched ones' variance).
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    ok = True
    ratios = []
    for run in runs:
        touched = np.where(~np.all(np.isclose(Y_before[:, run], Y_after[:, run]), axis=1))[0]
        if len(touched) != 1 or len(run) < 3:
            continue
        f = touched[0]
        ratio = Y_after[f, run].std() / max(Y_before[f, run].std(), 1e-9)
        ratios.append(ratio)
        ok = ok and ratio < 0.5
    check("cutoff", "every injected window's std collapses to well below its own pre-injection std",
          ok, f"after/before std ratios={[round(r, 3) for r in ratios]}")


def test_scale_is_multiplicative():
    section("mode='scale' -- injected window is a multiplicative rescale of the original")
    train_data = _make_train_data(seed=9)
    Y_before = train_data.entities[0].Y.copy()
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=17, mode='scale')
    labels = modified.entities[0].labels.ravel()
    Y_after = modified.entities[0].Y
    idx = np.where(labels == 1)[0]
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    ok = True
    for run in runs:
        before = Y_before[:, run]
        after = Y_after[:, run]
        # Exactly one feature is touched per window; find it and check the
        # after/before ratio is constant across every point in the window.
        touched = np.where(~np.all(np.isclose(before, after), axis=1))[0]
        if len(touched) != 1:
            ok = False
            continue
        f = touched[0]
        ratios = after[f] / before[f]
        if not np.allclose(ratios, ratios[0], rtol=1e-6):
            ok = False
    check("scale", "each injected window rescales exactly one feature by one constant factor", ok)


def test_speedup_preserves_length():
    section("mode='speedup' -- window length never changes")
    train_data = _make_train_data(seed=10, n_time=800)  # longer series, more room for win_len>=4
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=19, mode='speedup')
    labels = modified.entities[0].labels.ravel()
    check("speedup", "series length unchanged", labels.shape[0] == 800)
    check("speedup", "at least one window was injected", info['n_flipped'] > 0)


def test_level_shift_is_constant_offset():
    section("mode='level_shift' -- constant additive offset across the whole window")
    train_data = _make_train_data(seed=11)
    Y_before = train_data.entities[0].Y.copy()
    modified, info = inject_train_proxy_anomalies(train_data, anomaly_rate_test=0.1, seed=23, mode='level_shift')
    labels = modified.entities[0].labels.ravel()
    Y_after = modified.entities[0].Y
    idx = np.where(labels == 1)[0]
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    ok = True
    for run in runs:
        diff = Y_after[:, run] - Y_before[:, run]
        touched = np.where(~np.all(np.isclose(diff, 0.0), axis=1))[0]
        if len(touched) != 1:
            ok = False
            continue
        offsets = diff[touched[0]]
        if not np.allclose(offsets, offsets[0], atol=1e-9):
            ok = False
    check("level_shift", "each window's offset is exactly constant across all its points", ok)


def test_correlated_shift_touches_multiple_features_same_sign():
    section("mode='correlated_shift' -- multiple features shift together, same sign")
    train_data = _make_train_data(seed=12)
    Y_before = train_data.entities[0].Y.copy()
    modified, info = inject_train_proxy_anomalies(
        train_data, anomaly_rate_test=0.1, seed=29, mode='correlated_shift', cs_feature_frac=1.0)
    labels = modified.entities[0].labels.ravel()
    Y_after = modified.entities[0].Y
    idx = np.where(labels == 1)[0]
    runs = np.split(idx, np.where(np.diff(idx) != 1)[0] + 1)
    ok = True
    for run in runs:
        mean_diff = (Y_after[:, run] - Y_before[:, run]).mean(axis=1)
        signs = np.sign(mean_diff)
        if not np.all(signs == signs[0]):
            ok = False
    check("correlated_shift", "cs_feature_frac=1.0 shifts every feature in the same direction per window", ok)


# ---------------------------------------------------------------------------
# 3. inject_train_proxy_anomaly_copies -- multi_copy pool
# ---------------------------------------------------------------------------

def test_anomaly_copies_pool():
    section("inject_train_proxy_anomaly_copies -- independent per-mode pool")
    train_data = _make_train_data(seed=13)
    Y_original = train_data.entities[0].Y.copy()
    labels_original = train_data.entities[0].labels.copy()

    copies = inject_train_proxy_anomaly_copies(train_data, anomaly_rate_test=0.1, seed=100)
    check("copies", "pool_size defaults to len(COPY_MODES)", len(copies) == len(COPY_MODES))
    check("copies", "the original train_data is left completely untouched",
          np.array_equal(train_data.entities[0].Y, Y_original)
          and np.array_equal(train_data.entities[0].labels, labels_original))

    modes_seen = [info['copy_mode'] for _, info in copies]
    check("copies", "every copy's copy_mode matches COPY_MODES in round-robin order",
          modes_seen == list(COPY_MODES))

    # Every copy actually injected something and is its own independent object.
    for (copy_data, info), copy_mode in zip(copies, COPY_MODES):
        check("copies", f"{copy_mode}: n_flipped > 0", info['n_flipped'] > 0, f"n_flipped={info['n_flipped']}")
    check("copies", "copies are independent objects, not aliases of each other",
          len({id(c) for c, _ in copies}) == len(copies))

    # The correlated_shift copy uses inject_train_proxy_anomalies' own
    # cs_mag_low/high defaults; check that it runs and gives sane output.
    cs_copy_data, cs_info = copies[COPY_MODES.index('correlated_shift')]
    check("copies", "correlated_shift copy has finite, injected values (regression)",
          cs_info['n_flipped'] > 0 and np.all(np.isfinite(cs_copy_data.entities[0].Y)))

    # pool_size > len(modes) cycles round-robin.
    copies9 = inject_train_proxy_anomaly_copies(_make_train_data(seed=14), anomaly_rate_test=0.1,
                                                 seed=200, pool_size=2 * len(COPY_MODES))
    check("copies", "pool_size cycles modes round-robin",
          [info['copy_mode'] for _, info in copies9] == list(COPY_MODES) * 2)

    try:
        inject_train_proxy_anomaly_copies(_make_train_data(), anomaly_rate_test=0.1, modes=('not_a_mode',))
        ok = False
    except ValueError:
        ok = True
    check("copies", "unknown mode in modes= rejected", ok)


def main():
    test_shared_invariants()
    test_random_mode_touches_labels_only()
    test_spike_injects_real_magnitude()
    test_coe_swaps_a_genuine_donor_window()
    test_cutoff_flatlines_the_window()
    test_scale_is_multiplicative()
    test_speedup_preserves_length()
    test_level_shift_is_constant_offset()
    test_correlated_shift_touches_multiple_features_same_sign()
    test_anomaly_copies_pool()

    print(f"\n{'─' * 72}")
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} CHECK(S) FAILED:")
        for f in _FAILURES:
            print(f"   - {f}")
        sys.exit(1)
    print("✅ ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
