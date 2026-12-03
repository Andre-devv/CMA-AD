"""shared/metrics.py -- the metric functions every headline number in this
project comes from (composite F1, PR-AUC, range-based F1/PR-AUC, VUS-PR).

Includes regression tests that get_events() keeps the last point of a
trailing anomaly event and that adjust_predicts() backfills index 0.

Run (from the repo root):  python -m tests.test_metrics
"""
import sys

import numpy as np

from shared.metrics import (
    get_events,
    adjust_predicts,
    composite_f1_best,
    prauc,
    adjusted_precision_recall_f1_auc,
    range_based_precision_recall_f1_auc,
    get_range_vus_roc,
)

_FAILURES = []


def check(section_name, name, condition, detail=""):
    status = "ok" if condition else "FAIL"
    print(f"  [{status:>4}] {name}" + (f"  ({detail})" if detail else ""))
    if not condition:
        _FAILURES.append(f"{section_name}: {name} {detail}")


def section(title):
    print(f"\n── {title} " + "─" * max(0, 68 - len(title)))


# ---------------------------------------------------------------------------
# 1. get_events -- event-boundary detection
# ---------------------------------------------------------------------------

def test_get_events():
    section("get_events -- event boundary detection")

    check("events", "no anomalies -> no events",
          get_events(np.array([0, 0, 0, 0])) == {})
    check("events", "all anomalies -> one event spanning the whole series",
          get_events(np.array([1, 1, 1])) == {1: (0, 2)})
    check("events", "single interior event",
          get_events(np.array([0, 0, 1, 1, 1, 0, 0])) == {1: (2, 4)})
    check("events", "two separate events",
          get_events(np.array([0, 1, 1, 0, 0, 1, 0])) == {1: (1, 2), 2: (5, 5)})
    check("events", "event starting at index 0",
          get_events(np.array([1, 1, 0, 0])) == {1: (0, 1)})

    # Regression: a trailing event (series ends while still anomalous) must
    # include its actual last index, not stop one short.
    check("events", "trailing event includes the series' final index (regression)",
          get_events(np.array([0, 0, 1, 1, 1])) == {1: (2, 4)})
    check("events", "single-point trailing event",
          get_events(np.array([0, 0, 0, 1])) == {1: (3, 3)})
    check("events", "whole series is one trailing event (starts and ends anomalous)",
          get_events(np.array([1, 1, 1, 1])) == {1: (0, 3)})

    # breaks: force a split within an otherwise-continuous anomaly run.
    check("events", "a break point splits one continuous run into two events",
          get_events(np.array([1, 1, 1, 1]), breaks=[2]) == {1: (0, 1), 2: (2, 3)})


# ---------------------------------------------------------------------------
# 2. adjust_predicts -- point-adjustment (segment-wise backfill)
# ---------------------------------------------------------------------------

def test_adjust_predicts():
    section("adjust_predicts -- point-adjustment")

    # A hit anywhere inside a true segment backfills the whole segment.
    label = np.array([0, 0, 1, 1, 1, 0, 0])
    pred = np.array([0, 0, 0, 1, 0, 0, 0], dtype=bool)  # hit only at index 3 (mid-segment)
    out = adjust_predicts(score=np.zeros(7), label=label, pred=pred.copy())
    check("adjust", "a mid-segment hit backfills the whole true segment",
          np.array_equal(out.astype(int), [0, 0, 1, 1, 1, 0, 0]))

    # No hit anywhere in the segment -> nothing backfilled.
    pred_miss = np.array([0, 0, 0, 0, 0, 0, 0], dtype=bool)
    out_miss = adjust_predicts(score=np.zeros(7), label=label, pred=pred_miss.copy())
    check("adjust", "no hit in the segment -> prediction stays all-negative",
          np.array_equal(out_miss.astype(int), [0, 0, 0, 0, 0, 0, 0]))

    # Points outside any true segment are never force-adjusted.
    pred_fp = np.array([1, 0, 0, 0, 0, 0, 0], dtype=bool)  # false positive before the segment
    out_fp = adjust_predicts(score=np.zeros(7), label=label, pred=pred_fp.copy())
    check("adjust", "a false positive outside any segment is left as-is",
          np.array_equal(out_fp.astype(int), [1, 0, 0, 0, 0, 0, 0]))

    # Regression: a segment starting at array index 0 must also backfill index 0.
    label0 = np.array([1, 1, 1, 0, 0])
    pred0 = np.array([0, 0, 1, 0, 0], dtype=bool)  # hit only at index 2
    out0 = adjust_predicts(score=np.zeros(5), label=label0, pred=pred0.copy())
    check("adjust", "a segment starting at index 0 backfills index 0 too (regression)",
          np.array_equal(out0.astype(int), [1, 1, 1, 0, 0]))

    # Two independent segments: a hit in one must not leak into the other.
    label2 = np.array([1, 1, 0, 0, 1, 1])
    pred2 = np.array([0, 1, 0, 0, 0, 0], dtype=bool)  # hit only in the first segment
    out2 = adjust_predicts(score=np.zeros(6), label=label2, pred=pred2.copy())
    check("adjust", "a hit in one segment does not adjust an unrelated segment",
          np.array_equal(out2.astype(int), [1, 1, 0, 0, 0, 0]))

    # calc_latency: latency counts only backfilled (not already-True) points.
    label3 = np.array([0, 1, 1, 1, 0])
    pred3 = np.array([0, 0, 0, 1, 0], dtype=bool)  # hit at the last point of the segment
    out3, latency = adjust_predicts(score=np.zeros(5), label=label3, pred=pred3.copy(), calc_latency=True)
    check("adjust", "calc_latency counts the two backfilled points (indices 1, 2)",
          np.isclose(latency, 2 / (1 + 1e-4)), f"latency={latency}")

    try:
        adjust_predicts(score=np.zeros(3), label=np.zeros(4), pred=np.zeros(4, dtype=bool))
        ok = False
    except ValueError:
        ok = True
    check("adjust", "mismatched score/label length raises ValueError", ok)


# ---------------------------------------------------------------------------
# 3. composite_f1_best -- event-recall x point-precision, best-threshold sweep
# ---------------------------------------------------------------------------

def test_composite_f1_best():
    section("composite_f1_best -- event-based F1 sweep")

    y_true = np.array([0, 0, 1, 1, 1, 0, 0, 1, 1, 0], dtype=float)
    y_perfect = y_true.copy()
    f1, thr = composite_f1_best(y_true, y_perfect)
    check("composite", "perfect scores (== labels) -> F1 == 1.0", np.isclose(f1, 1.0), f"{f1:.4f}")

    # Constant scores are degenerate: every threshold in the sweep equals
    # the score itself, so `score >= threshold` predicts everything
    # positive -- precision = n_true/n = 0.5, recall = 1.0 (every event is
    # trivially covered), F1 = 2*0.5*1/(0.5+1) = 2/3.
    y_scores_const = np.zeros_like(y_true)
    f1_const, _ = composite_f1_best(y_true, y_scores_const)
    check("composite", "constant scores predict everything positive -> F1 == 2/3",
          np.isclose(f1_const, 2 / 3), f"{f1_const:.4f}")

    # Degenerate fold: no true anomalies -> perfect by convention.
    y_all_normal = np.zeros(10)
    f1_deg, thr_deg = composite_f1_best(y_all_normal, np.random.default_rng(0).random(10))
    check("composite", "no true anomalies -> degenerate perfect score (1.0)",
          np.isclose(f1_deg, 1.0))

    # Regression: a detector that perfectly isolates a TRAILING event (fires
    # only on its final point) must score a clean, correct 1.0 -- this is
    # exactly the get_events off-by-one this file's docstring documents.
    y_true_trail = np.array([0] * 10 + [1] * 5, dtype=float)
    y_scores_trail = np.array([0] * 10 + [0, 0, 0, 0, 1], dtype=float)
    f1_trail, _ = composite_f1_best(y_true_trail, y_scores_trail)
    check("composite", "a detector firing only on a trailing event's last point scores 1.0 (regression)",
          np.isclose(f1_trail, 1.0), f"{f1_trail:.4f}")

    # Ranking sanity: a noisier detector should never beat a perfect one.
    rng = np.random.default_rng(1)
    y_noisy = y_true + rng.normal(0, 0.3, size=y_true.shape)
    f1_noisy, _ = composite_f1_best(y_true, y_noisy)
    check("composite", "perfect detector scores >= a noisy version of itself",
          f1 >= f1_noisy - 1e-9, f"perfect={f1:.4f} noisy={f1_noisy:.4f}")


# ---------------------------------------------------------------------------
# 4. prauc / adjusted_precision_recall_f1_auc
# ---------------------------------------------------------------------------

def test_prauc():
    section("prauc -- adjusted PR-AUC")
    rng = np.random.default_rng(2)
    N = 200
    y_true = (rng.random(N) < 0.15).astype(int)
    y_perfect = y_true.astype(float)
    y_random = rng.random(N)

    p_perfect = prauc(y_true, y_perfect)
    p_random = prauc(y_true, y_random)
    check("prauc", "perfect separation scores near the ceiling", p_perfect > 0.95, f"{p_perfect:.4f}")
    check("prauc", "perfect > random", p_perfect > p_random, f"{p_perfect:.4f} vs {p_random:.4f}")
    check("prauc", "PR-AUC is bounded in [0, 1]", 0.0 <= p_perfect <= 1.0 and 0.0 <= p_random <= 1.0)

    # Regression: prauc's unadjusted path (segment_adjust=False) must not
    # crash -- it used to call sklearn's average_precision_score with a
    # stale kwarg name.
    p_unadjusted = prauc(y_true, y_perfect, segment_adjust=False)
    check("prauc", "segment_adjust=False no longer crashes (regression)",
          np.isfinite(p_unadjusted) and p_unadjusted > 0.9, f"{p_unadjusted:.4f}")

    # A constant score vector is degenerate (adjusted_precision_recall_f1_auc
    # normalises it to a flat 0.5) but must not raise.
    y_const = np.full(N, 0.5)
    _, _, _, prauc_const, _ = adjusted_precision_recall_f1_auc(y_true, y_const)
    check("prauc", "constant scores do not raise", np.isfinite(prauc_const), f"{prauc_const:.4f}")


# ---------------------------------------------------------------------------
# 5. range_based_precision_recall_f1_auc
# ---------------------------------------------------------------------------

def test_range_based_metrics():
    section("range_based_precision_recall_f1_auc")
    rng = np.random.default_rng(4)
    N = 150
    y_true = (rng.random(N) < 0.1).astype(int)
    y_perfect = y_true.astype(float)
    y_random = rng.random(N)

    _, _, f1_perfect, prauc_perfect, _ = range_based_precision_recall_f1_auc(y_true, y_perfect, window_size=5)
    _, _, f1_random, prauc_random, _ = range_based_precision_recall_f1_auc(y_true, y_random, window_size=5)
    check("range", "perfect scores beat random on both F1 and PR-AUC",
          f1_perfect > f1_random and prauc_perfect > prauc_random,
          f"F1 {f1_perfect:.3f} vs {f1_random:.3f}, PR-AUC {prauc_perfect:.3f} vs {prauc_random:.3f}")
    check("range", "range F1 is bounded in [0, 1]", 0.0 <= f1_perfect <= 1.0)

    # Auto-selected window_size (None) must not crash and stays in its
    # documented [10, 1000] clamp for this array length.
    _, _, f1_auto, _, _ = range_based_precision_recall_f1_auc(y_true, y_perfect, window_size=None)
    check("range", "auto window_size runs without error", np.isfinite(f1_auto))


# ---------------------------------------------------------------------------
# 6. get_range_vus_roc -- thin wrapper sanity check (vendored VUS internals
# are out of scope here)
# ---------------------------------------------------------------------------

def test_get_range_vus_roc():
    section("get_range_vus_roc -- VUS-PR/VUS-ROC wrapper")
    rng = np.random.default_rng(5)
    N = 300
    y_true = (rng.random(N) < 0.1).astype(int)
    y_perfect = y_true.astype(float)
    y_random = rng.random(N)

    m_perfect = get_range_vus_roc(y_perfect, y_true, slidingWindow=5)
    m_random = get_range_vus_roc(y_random, y_true, slidingWindow=5)
    for key in ('R_AUC_ROC', 'R_AUC_PR', 'VUS_ROC', 'VUS_PR'):
        check("vus", f"{key} present and bounded in [0, 1]",
              key in m_perfect and 0.0 <= m_perfect[key] <= 1.0, f"{m_perfect.get(key)}")
    check("vus", "VUS_PR: perfect > random",
          m_perfect['VUS_PR'] > m_random['VUS_PR'],
          f"{m_perfect['VUS_PR']:.4f} vs {m_random['VUS_PR']:.4f}")
    check("vus", "VUS_ROC: perfect > random",
          m_perfect['VUS_ROC'] > m_random['VUS_ROC'],
          f"{m_perfect['VUS_ROC']:.4f} vs {m_random['VUS_ROC']:.4f}")


def main():
    test_get_events()
    test_adjust_predicts()
    test_composite_f1_best()
    test_prauc()
    test_range_based_metrics()
    test_get_range_vus_roc()

    print(f"\n{'─' * 72}")
    if _FAILURES:
        print(f"❌ {len(_FAILURES)} CHECK(S) FAILED:")
        for f in _FAILURES:
            print(f"   - {f}")
        sys.exit(1)
    print("✅ ALL CHECKS PASSED")


if __name__ == "__main__":
    main()
