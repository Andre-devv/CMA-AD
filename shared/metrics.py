# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

# Metrics to evaluate the quality of model selection.
# Vendored base + thesis additions.

import random
from typing import Optional, List, Union

import numpy as np
from scipy.stats import kendalltau, norm
from sklearn.metrics import ndcg_score, average_precision_score, precision_score

from shared.utils.vus_utils import metricor
from shared.vus.robustness_eval import generate_curve

np.random.seed(42)
random.seed(42)


def f1_score(predict, actual):
    # Defensive: Convert tensors to numpy
    if hasattr(predict, 'detach'):
        predict = predict.detach().cpu().numpy()
    if hasattr(actual, 'detach'):
        actual = actual.detach().cpu().numpy()
    
    # Ensure numpy arrays
    predict = np.asarray(predict)
    actual = np.asarray(actual)
    
    TP = np.sum(predict * actual)
    TN = np.sum((1 - predict) * (1 - actual))
    FP = np.sum(predict * (1 - actual))
    FN = np.sum((1 - predict) * actual)
    precision = TP / (TP + FP + 0.00001)
    recall = TP / (TP + FN + 0.00001)
    f1 = 2 * precision * recall / (precision + recall + 0.00001)
    return f1, precision, recall, TP, TN, FP, FN


def f1_soft_score(predict, actual):
    # Predict: 1/0
    # Actual: [0,1]
    actual = actual / np.max(actual)

    negatives = 1 * (actual == 0)

    TP = np.sum(predict * actual)  # weighted by actual
    TN = np.sum((1 - predict) * (negatives))
    FP = np.sum(predict * (negatives))
    FN = np.sum((1 - predict) * actual)  # weighted by actual
    precision = TP / (TP + FP * np.mean(actual[actual > 0]) + 0.00001)
    recall = TP / (TP + FN + 0.00001)
    f1 = 2 * precision * recall / (precision + recall + 0.00001)

    return f1, precision, recall, TP, TN, FP, FN


def get_events(y_test, outlier=1, normal=0, breaks=[]):
    events = dict()
    label_prev = normal
    event = 0  # corresponds to no event
    event_start = 0
    for tim, label in enumerate(y_test):
        if label == outlier:
            if label_prev == normal:
                event += 1
                event_start = tim
            elif tim in breaks:
                # A break point was hit, end current event and start new one
                event_end = tim - 1
                events[event] = (event_start, event_end)
                event += 1
                event_start = tim

        else:
            # event_by_time_true[tim] = 0
            if label_prev == outlier:
                event_end = tim - 1
                events[event] = (event_start, event_end)
        label_prev = label

    if label_prev == outlier:
        # Trailing event: the series ends while still anomalous, so tim
        # (the last index) is itself part of the event -- unlike the two
        # in-loop closures above, where tim has already moved past the
        # event onto a normal point and tim-1 is the true last index.
        event_end = tim
        events[event] = (event_start, event_end)
    return events


def get_composite_fscore_raw(pred_labels, y_test, return_prec_rec=False):
    pred_labels_binary = (pred_labels > 0.5).astype(int)
    true_events = get_events(y_test)
    tp = np.sum([pred_labels_binary[start:end + 1].any() for start, end in true_events.values()])
    fn = len(true_events) - tp
    rec_e = tp / (tp + fn)
    prec_t = precision_score(y_test, pred_labels_binary)
    fscore_c = 2 * rec_e * prec_t / (rec_e + prec_t)
    if prec_t == 0 and rec_e == 0:
        fscore_c = 0
    if return_prec_rec:
        return prec_t, rec_e, fscore_c
    return fscore_c


def get_composite_fscore_from_scores(score_t_test, thres, true_events, prec_t, return_prec_rec=False):
    pred_labels = score_t_test > thres
    tp = np.sum([pred_labels[start:end + 1].any() for start, end in true_events.values()])
    fn = len(true_events) - tp
    rec_e = tp / (tp + fn)
    fscore_c = 2 * rec_e * prec_t / (rec_e + prec_t)
    if prec_t == 0 and rec_e == 0:
        fscore_c = 0
    if return_prec_rec:
        return prec_t, rec_e, fscore_c
    return fscore_c


def composite_f1_best(y_true, y_scores, n_splits=1000):
    """Best *composite event* F1 over a threshold sweep, plus the threshold:
    event-based recall (a contiguous true event counts as detected if any
    point in it is flagged) x point-wise precision -- the RAMSeS paper's
    reported F1 protocol. Vectorized (cumulative-sum trick over
    a (n_splits, N) boolean matrix), verified numerically identical to the
    original per-event Python loop.

    Returns
    -------
    (best_f1, best_threshold)
    """
    y_true = np.asarray(y_true).ravel()
    y_scores = np.asarray(y_scores).ravel()
    true_events = get_events(y_true)
    # Degenerate fold: no anomaly event → any all-normal prediction is perfect,
    # matching best_f1_linspace's no-positive convention.
    if len(true_events) == 0 or np.sum(y_true) == 0:
        return 1.0, float(y_scores.max()) + 1.0

    thresholds = np.linspace(y_scores.min(), y_scores.max(), n_splits)
    K = len(true_events)

    # (T, N) boolean prediction matrix, one row per threshold.
    pred = (y_scores[None, :] >= thresholds[:, None])

    # Event-based recall via a cumulative-sum trick: any(pred[s:e+1]) <=>
    # csum[e+1] - csum[s] > 0, for every threshold row at once instead of a
    # per-event .any() call inside a Python loop.
    csum = np.concatenate(
        [np.zeros((thresholds.shape[0], 1), dtype=np.int64), np.cumsum(pred, axis=1, dtype=np.int64)],
        axis=1,
    )
    starts = np.fromiter((s for s, e in true_events.values()), dtype=np.int64, count=K)
    ends = np.fromiter((e for s, e in true_events.values()), dtype=np.int64, count=K)
    event_counts = csum[:, ends + 1] - csum[:, starts]            # (T, K)
    tp_events = (event_counts > 0).sum(axis=1)                    # (T,)
    rec_e = tp_events / K                                          # event-based recall

    n_pred = pred.sum(axis=1)                                     # (T,)
    tp_points = (pred & y_true.astype(bool)[None, :]).sum(axis=1)
    prec_t = np.where(n_pred > 0, tp_points / np.maximum(n_pred, 1), 0.0)  # point precision

    denom = prec_t + rec_e
    f = np.where(denom > 0, 2 * prec_t * rec_e / np.where(denom > 0, denom, 1), 0.0)

    fmax = f.max()
    if fmax <= 0.0:
        # Matches the original loop's initial (best_f1=0.0, best_thr=thresholds[-1])
        # never being strictly improved upon when every threshold scores f=0.
        return 0.0, float(thresholds[-1])
    best_idx = int(np.argmax(f))  # first occurrence -- matches the loop's strict '>' update
    return float(f[best_idx]), float(thresholds[best_idx])


def composite_f1_at_threshold(y_true, y_scores, threshold):
    """composite_f1_best's metric (event recall x point precision) at one
    fixed threshold instead of a sweep. Returns (f1, precision, recall)."""
    y_true = np.asarray(y_true).ravel()
    y_scores = np.asarray(y_scores).ravel()
    true_events = get_events(y_true)
    if len(true_events) == 0 or np.sum(y_true) == 0:
        return 1.0, 1.0, 1.0

    pred = y_scores >= threshold
    tp_events = sum(1 for s, e in true_events.values() if pred[s:e + 1].any())
    rec_e = tp_events / len(true_events)

    n_pred = int(pred.sum())
    tp_points = int(np.sum(pred & y_true.astype(bool)))
    prec_t = tp_points / n_pred if n_pred > 0 else 0.0

    denom = prec_t + rec_e
    f1 = (2.0 * prec_t * rec_e / denom) if denom > 0 else 0.0
    return float(f1), float(prec_t), float(rec_e)


def adjust_predicts(score, label,
                    threshold=None,
                    pred=None,
                    calc_latency=False):
    """
    Calculate adjusted predict labels using given `score`, `threshold` (or given `pred`) and `label`.
    Args:
        score (np.ndarray): The anomaly score
        label (np.ndarray): The ground-truth label
        threshold (float): The threshold of anomaly score.
            A point is labeled as "anomaly" if its score is lower than the threshold.
        pred (np.ndarray or None): if not None, adjust `pred` and ignore `score` and `threshold`,
        calc_latency (bool):
    Returns:
        np.ndarray: predict labels
    """
    if len(score) != len(label):
        raise ValueError("score and label must have the same length")
    score = np.asarray(score)
    label = np.asarray(label)
    latency = 0
    if pred is None:
        predict = score < threshold
    else:
        predict = pred
    actual = label > 0.1
    anomaly_state = False
    anomaly_count = 0
    for i in range(len(score)):
        if actual[i] and predict[i] and not anomaly_state:
            anomaly_state = True
            anomaly_count += 1
            for j in range(i, -1, -1):  # inclusive of j=0 -- a segment starting at index 0 must backfill too
                if not actual[j]:
                    break
                else:
                    if not predict[j]:
                        predict[j] = True
                        latency += 1
        elif not actual[i]:
            anomaly_state = False
        if anomaly_state:
            predict[i] = True
    if calc_latency:
        return predict, latency / (anomaly_count + 1e-4)
    else:
        return predict


def best_f1_linspace(scores, labels, n_splits, segment_adjust, f1_type='standard'):
    # Defensive fix: Convert PyTorch tensors to NumPy arrays if needed
    if hasattr(scores, 'detach'):  # Check if it's a PyTorch tensor
        scores = scores.detach().cpu().numpy()
    if hasattr(labels, 'detach'):  # Check if it's a PyTorch tensor
        labels = labels.detach().cpu().numpy()
    
    # Ensure both are 1D numpy arrays
    scores = np.asarray(scores).flatten()
    labels = np.asarray(labels).flatten()
    
    # Validate lengths match
    if len(scores) != len(labels):
        raise ValueError(f"Shape mismatch in best_f1_linspace: scores={len(scores)}, labels={len(labels)}")
    
    best_threshold = 0
    best_f1 = 0
    thresholds = np.linspace(scores.min(), scores.max(), n_splits)

    if np.sum(labels) > 0:
        for threshold in thresholds:
            predict = scores >= threshold
            if segment_adjust:
                predict = adjust_predicts(score=scores, label=(labels > 0), threshold=None, pred=predict,
                                          calc_latency=False)
            if f1_type == 'standard':
                f1, *_ = f1_score(predict, labels)
            elif f1_type == 'soft':
                f1, *_ = f1_soft_score(predict, labels)

            if f1 > best_f1:
                best_threshold = threshold
                best_f1 = f1
    else:
        best_threshold = scores.max() + 1
        best_f1 = 1

    predict = scores >= best_threshold
    if segment_adjust:
        predict = adjust_predicts(score=scores, label=(labels > 0), threshold=None, pred=predict, calc_latency=False)

    if f1_type == 'standard':
        f1, precision, recall, *_ = f1_score(predict, labels)
    elif f1_type == 'soft':
        f1, precision, recall, *_ = f1_soft_score(predict, labels)

    return f1, precision, recall, predict, labels, best_threshold


def normalize_scores(scores, interval_size):
    scores_normalized = []
    for score in scores:
        n_intervals = int(np.ceil(len(score) / interval_size))
        score_normalized = []
        for i in range(n_intervals):
            min_timestamp = i * interval_size
            max_timestamp = (i + 1) * interval_size
            std = score[:max_timestamp].std()
            score_interval = score[min_timestamp:max_timestamp] / std
            score_normalized.append(score_interval)
        score_normalized = np.hstack(score_normalized)
        scores_normalized.append(score_normalized)
    return scores_normalized


def adjusted_precision_recall_f1_auc(y_true: np.ndarray, y_scores: np.ndarray, n_splits=750):
    """Compute adjusted precision, recall, PR-AUC (average precision) and
    predictions. Two fixes over naive threshold-order integration (a missing
    recall=0 sentinel endpoint, and sorting by recall before taking the
    precision envelope) -- without them PR-AUC can silently read 0.0 on a
    well-separated score vector.
    """
    from sklearn.metrics import auc

    lo, hi = float(y_scores.min()), float(y_scores.max())
    y_scores = np.full_like(y_scores, 0.5) if hi - lo < 1e-8 else (y_scores - lo) / (hi - lo)
    thresholds = np.append(np.linspace(y_scores.min(), y_scores.max(), n_splits), y_scores.max() + 1e-6)
    adjusted_precision = np.zeros(thresholds.shape)
    adjusted_recall = np.zeros(thresholds.shape)
    adjusted_f1 = np.zeros(thresholds.shape)

    for i, threshold in enumerate(thresholds):
        y_pred = y_scores >= threshold
        y_pred = adjust_predicts(score=y_scores, label=(y_true > 0), threshold=None, pred=y_pred, calc_latency=False)
        adjusted_f1[i], adjusted_precision[i], adjusted_recall[i], *_ = f1_score(y_pred, y_true)

    # Best F1/threshold ignore the sentinel row (predicts nothing -- never
    # the best cut, but exclude explicitly rather than rely on it losing).
    real = slice(0, -1)
    best_adjusted_f1 = np.max(adjusted_f1[real])
    best_threshold = thresholds[real][np.argmax(adjusted_f1[real])]

    order = np.argsort(adjusted_recall)
    recall_sorted = adjusted_recall[order]
    precision_envelope = np.maximum.accumulate(adjusted_precision[order][::-1])[::-1]
    adjusted_prauc = auc(recall_sorted, precision_envelope)

    adjusted_y_pred = y_scores >= best_threshold
    adjusted_y_pred = adjust_predicts(score=y_scores, label=(y_true > 0), threshold=None, pred=adjusted_y_pred,
                                      calc_latency=False)

    return adjusted_precision, adjusted_recall, best_adjusted_f1, adjusted_prauc, adjusted_y_pred


def range_based_precision_recall_f1_auc(y_true: np.ndarray, y_scores: np.ndarray, n_splits=1000, window_size=None):
    """Compute range-based precision, recall, range-based F1, PR-AUC, and
    predictions. Same sentinel-threshold and precision-envelope fixes as
    adjusted_precision_recall_f1_auc."""
    from sklearn.metrics import auc

    if window_size is None:
        # 10% of dataset size, capped [10, 1000] -- prevents window >=
        # dataset size, which would make every point see global metrics.
        window_size = max(10, min(1000, len(y_true) // 10))
        from loguru import logger
        logger.debug(f"Auto-selected window_size={window_size} for dataset of size {len(y_true)}")

    thresholds = np.append(np.linspace(y_scores.min(), y_scores.max(), n_splits), y_scores.max() + 1e-6)
    range_precision = np.zeros(thresholds.shape)
    range_recall = np.zeros(thresholds.shape)
    range_f1 = np.zeros(thresholds.shape)
    for i, threshold in enumerate(thresholds):
        y_pred = y_scores >= threshold
        y_pred = adjust_predicts(score=y_scores, label=(y_true > 0), threshold=None, pred=y_pred, calc_latency=False)
        for idx in range(len(y_pred)):
            start_idx = max(0, idx - window_size)
            end_idx = min(len(y_pred), idx + window_size + 1)

            TP = np.sum((y_pred[start_idx:end_idx] == 1) & (y_true[start_idx:end_idx] == 1))
            FP = np.sum((y_pred[start_idx:end_idx] == 1) & (y_true[start_idx:end_idx] == 0))
            FN = np.sum((y_pred[start_idx:end_idx] == 0) & (y_true[start_idx:end_idx] == 1))

            precision = TP / (TP + FP + 0.00001)
            recall = TP / (TP + FN + 0.00001)
            f1 = 2 * precision * recall / (precision + recall + 0.00001)

            range_precision[i] += precision
            range_recall[i] += recall
            range_f1[i] += f1

        range_precision[i] /= len(y_pred)
        range_recall[i] /= len(y_pred)
        range_f1[i] /= len(y_pred)

    # Best F1/threshold ignore the sentinel row (predicts nothing).
    real = slice(0, -1)
    best_range_f1 = np.max(range_f1[real])
    best_threshold = thresholds[real][np.argmax(range_f1[real])]

    order = np.argsort(range_recall)  # sort by recall + precision envelope, see notes
    range_prauc = auc(range_recall[order], np.maximum.accumulate(range_precision[order][::-1])[::-1])

    # Adjusting final predictions
    adjusted_y_pred = y_scores >= best_threshold
    adjusted_y_pred = adjust_predicts(score=y_scores, label=(y_true > 0), threshold=None, pred=adjusted_y_pred,
                                      calc_latency=False)

    return range_precision, range_recall, best_range_f1, range_prauc, adjusted_y_pred


def get_range_vus_roc(score, labels, slidingWindow):
    grader = metricor()
    R_AUC_ROC, R_AUC_PR, _, _, _ = grader.RangeAUC(labels=labels, score=score, window=slidingWindow, plot_ROC=True)
    _, _, _, _, _, _, VUS_ROC, VUS_PR = generate_curve(labels, score, 2 * slidingWindow)
    metrics = {'R_AUC_ROC': R_AUC_ROC, 'R_AUC_PR': R_AUC_PR, 'VUS_ROC': VUS_ROC, 'VUS_PR': VUS_PR}

    return metrics


# For centrality
def kendalltau_topk(a: np.array, b: np.array, k: int = 60):
    """Kendall's Tau correlation between the top-k elements according to a
    """
    idxs = np.argsort(-a)[:k]
    return kendalltau(a[idxs], b[idxs])


def ndcg(y_true: np.ndarray,
         y_score: np.ndarray,
         top_k: Optional[int] = None) -> float:
    # Normalized Discounted Cumulative Gain of the predicted model scores
    return ndcg_score(y_true=y_true,
                      y_score=y_score,
                      ignore_ties=True,
                      k=top_k)


def average_prauc(praucs: Union[List, np.ndarray]):
    # Average PR-AUCs of all the algorithm
    return np.mean(praucs)


def mean_reciprocal_rank(y_true: np.ndarray,
                         y_score: np.ndarray,
                         top_k: Optional[int] = None) -> float:
    """
    https://en.wikipedia.org/wiki/Mean_reciprocal_rank
    """
    if top_k is None: top_k = 1

    sorted_model_preferences = sorted(zip(np.arange(len(y_score)), y_score),
                                      key=lambda x: x[1],
                                      reverse=True)
    sorted_model_pred_ranks = [i[0] for i in sorted_model_preferences]
    sorted_model_praucs = sorted(zip(np.arange(len(y_true)), y_true),
                                 key=lambda x: x[1],
                                 reverse=True)
    sorted_model_true_ranks = [i[0] for i in sorted_model_praucs]

    top_k_reciprocal_rank = 0
    for i in range(top_k):
        for rank, model_id in enumerate(sorted_model_true_ranks):
            if model_id == sorted_model_pred_ranks[i]:
                top_k_reciprocal_rank = top_k_reciprocal_rank + (1 /
                                                                 (rank + 1))

    return top_k_reciprocal_rank / top_k


METRICS_NAMES = [
    'PR-AUC of Top-1 Predicted Model', 'PR-AUC of Top-k Predicted Model',
    'Average PR-AUC', 'Range of PR-AUC', 'PR-AUC of Best Model',
    'PR-AUC of Top-3 Best Models', "Kendall's Tau Corr."
]


def get_metric_names():
    return METRICS_NAMES


def evaluate_model_selection(prauc: np.ndarray,
                             y_pred: np.ndarray,
                             k: int = 5) -> dict:
    """Evaluation metrics for model selection: prauc is each model's PR-AUC,
    y_pred its predicted rank; k controls top-k accuracy/ndcg."""
    chosen_model_prauc = prauc[y_pred[0]]
    chosen_top_k_prauc = np.mean(prauc[y_pred[:k]])
    mean_prauc = average_prauc(prauc)
    highest_prauc = np.max(prauc)
    highest_top_k_prauc = np.mean(prauc[np.argsort(-1 * prauc)[:k]])
    range_prauc = np.max(prauc) - np.min(prauc)

    corr_k, _ = kendalltau(x=prauc, y=y_pred)

    metrics_values = [
        chosen_model_prauc, chosen_top_k_prauc, mean_prauc, range_prauc,
        highest_prauc, highest_top_k_prauc, corr_k
    ]

    return dict(zip(METRICS_NAMES, metrics_values))


# Metrics to perform model selection - Prediction Errors surrogate metric


def gaussian_likelihood(Y: np.ndarray,
                        Y_hat: np.ndarray,
                        Y_sigma: np.ndarray,
                        mask: Optional[np.ndarray] = None,
                        tol: float = 1e-6) -> float:
    # tensor to numpy
    Y = Y.numpy()
    Y_hat = Y_hat.numpy()
    Y_sigma = Y_sigma.numpy()
    mask = mask.numpy()

    if np.sum(np.isnan(Y_sigma)) > 0:
        pred_std = np.std(Y - Y_hat, axis=1, keepdims=True) + tol
    else:
        pred_std = Y_sigma + tol

    likelihood = norm.pdf((Y - Y_hat) / pred_std, loc=0, scale=1)
    likelihood = mask * likelihood
    return np.sum(likelihood) / np.sum(mask)  # Average likelihood


def mse(Y: np.ndarray,
        Y_hat: np.ndarray,
        Y_sigma: np.ndarray,
        mask: Optional[np.ndarray] = None) -> float:
    """mse = mean((Y - Y_hat)^2), optionally masked."""
    Y, Y_hat, Y_sigma, mask = Y.numpy(), Y_hat.numpy(), Y_sigma.numpy(), mask.numpy()
    if mask is None:
        return np.mean(np.square((Y - Y_hat)))
    return (np.sum(np.square(mask * (Y - Y_hat)))) / np.sum(mask)


def mae(Y: np.ndarray,
        Y_hat: np.ndarray,
        Y_sigma: np.ndarray,
        mask: Optional[np.ndarray] = None) -> float:
    """mae = mean(|Y - Y_hat|), optionally masked."""
    Y, Y_hat, Y_sigma, mask = Y.numpy(), Y_hat.numpy(), Y_sigma.numpy(), mask.numpy()
    if mask is None:
        return np.mean(np.abs((Y - Y_hat)))
    return (np.sum(np.abs(mask * (Y - Y_hat)))) / np.sum(mask)


def mape(Y: np.ndarray,
         Y_hat: np.ndarray,
         Y_sigma: np.ndarray,
         mask: Optional[np.ndarray] = None,
         tol: float = 1e-6) -> float:
    """mape = mean(|Y - Y_hat| / |Y|), optionally masked. tol avoids
    division by zero."""
    Y, Y_hat, Y_sigma, mask = Y.numpy(), Y_hat.numpy(), Y_sigma.numpy(), mask.numpy()
    Y = Y + tol
    Y_hat = Y_hat + tol
    if mask is None:
        return np.mean(np.abs(Y - Y_hat) / np.abs(Y))
    return (np.sum(mask * (np.abs(Y - Y_hat) / np.abs(Y)))) / np.sum(mask)


def smape(Y: np.ndarray,
          Y_hat: np.ndarray,
          Y_sigma: np.ndarray,
          mask: Optional[np.ndarray] = None,
          tol: float = 1e-6) -> float:
    """smape = 2 * mean(|Y - Y_hat| / (|Y| + |Y_hat|)), optionally masked."""
    Y, Y_hat, Y_sigma, mask = Y.numpy(), Y_hat.numpy(), Y_sigma.numpy(), mask.numpy()
    Y = Y + tol
    Y_hat = Y_hat + tol
    if mask is None:
        return 2 * np.mean(np.abs(Y - Y_hat) / (np.abs(Y) + np.abs(Y_hat)))
    return 2 * (np.sum(mask * (np.abs(Y - Y_hat) / (np.abs(Y) + np.abs(Y_hat))))) / np.sum(mask)


# Synthetic anomaly injection

def prauc(Y: np.ndarray,
          Y_scores: np.ndarray,
          segment_adjust: bool = False,
          n_splits: int = 1000) -> float:
    """Area under the precision-recall curve, unadjusted by default.
    segment_adjust=True credits a whole anomaly event for one hit anywhere
    in it, inflating PR-AUC on entities with few/long events -- never use
    it as the headline number.
    n_splits default of 1000 matches _threshold_search_f1_adjusted's grid.
    """
    if not segment_adjust:
        PR_AUC = average_precision_score(y_true=Y, y_score=Y_scores)
    else:
        PR_AUC = adjusted_precision_recall_f1_auc(Y,
                                                  Y_scores,
                                                  n_splits=n_splits)[3]

    return PR_AUC


def bias_rank_correlation(S_proxy, y_proxy, S_real, y_real):
    """Spearman rank correlation between per-detector AP against a proxy
    label set (e.g. injected train) and per-detector AP against the real
    label set (e.g. test) -- the quantitative form of "the detector the
    injection favours isn't the detector the real anomalies favour".
    S_proxy/S_real: (N, M) raw per-detector score matrices, same M and
    column order on both sides. Returns (rho, pval); (nan, nan) if either
    side is degenerate (every detector tied, e.g. an unlearnable proxy).
    """
    from scipy.stats import spearmanr
    M = S_proxy.shape[1]
    proxy_ap = np.array([prauc(y_proxy, S_proxy[:, i], segment_adjust=False) for i in range(M)])
    real_ap = np.array([prauc(y_real, S_real[:, i], segment_adjust=False) for i in range(M)])
    if np.allclose(proxy_ap, proxy_ap[0]) or np.allclose(real_ap, real_ap[0]):
        return float('nan'), float('nan')
    rho, pval = spearmanr(proxy_ap, real_ap)
    return float(rho), float(pval)


# Test Sequence Precision Delay

def sequence_precision_delay(y_true, y_scores, n_splits=1000, max_delay=5):
    """Sequence Precision Delay for scored outputs over multiple thresholds."""
    thresholds = np.linspace(y_scores.min(), y_scores.max(), n_splits)
    spd_precision = np.zeros(thresholds.shape)
    spd_delay = np.zeros(thresholds.shape)

    for i, threshold in enumerate(thresholds):
        y_pred = y_scores >= threshold
        y_pred = adjust_predicts(score=y_scores, label=(y_true > 0), threshold=None, pred=y_pred, calc_latency=False)

        delay_sum = 0
        true_positives = 0

        for idx in range(len(y_pred)):
            if y_true[idx] == 1:
                for j in range(idx, min(idx + max_delay, len(y_pred))):
                    if y_pred[j] == 1:
                        true_positives += 1
                        delay_sum += j - idx
                        break

        spd_precision[i] = true_positives / np.sum(y_true) if np.sum(y_true) > 0 else 0
        spd_delay[i] = delay_sum / true_positives if true_positives > 0 else 0

    best_spd_precision = np.max(spd_precision)
    best_spd_delay = np.mean(spd_delay)

    return best_spd_precision, best_spd_delay


# Mutual information
from sklearn.metrics import mutual_info_score


def calculate_mutual_information(Y: np.ndarray, Y_scores: np.ndarray, normalize: bool = False) -> float:
    """Mutual Information between true labels and predicted scores;
    normalize scales it to [0, 1]."""
    mi = mutual_info_score(Y, Y_scores)
    if normalize:
        max_mi = min(np.log(np.unique(Y).size), np.log(np.unique(Y_scores).size))
        mi /= max_mi
    return mi


def calculate_cdi(RC, NC, NA, weights=None):
    """Composite Difficulty Index: a weighted sum of Relative Contrast (RC),
    Normalized Clusteredness of Abnormal Points (NC), and Normalized
    Adjacency of Normal/Abnormal Cluster (NA). weights defaults to equal
    thirds and is renormalised to sum to 1."""
    if weights is None:
        weights = [1 / 3, 1 / 3, 1 / 3]
    total_weight = sum(weights)
    weights = [w / total_weight for w in weights]
    return weights[0] * RC + weights[1] * NC + weights[2] * NA