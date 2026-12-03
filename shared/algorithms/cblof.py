
from shared.algorithms.base_model import PyMADModel
import torch as t
import torch.nn as nn
import numpy as np
from pyod.models.cblof import CBLOF
from shared.utils.utils import de_unfold
import random
class TsadCblof(PyMADModel):

    def __init__(self, window_size=1, window_step=1,contamination = 0.1, n_clusters=8, device=None):
        super(TsadCblof, self).__init__()

        # n_clusters default (8) matches pyod's own CBLOF default, so every
        # existing contamination-only call site is unaffected.
        self.contamination = contamination
        self.n_clusters = n_clusters
        self.model = CBLOF(contamination=self.contamination, n_clusters=self.n_clusters)
        self.window_size = window_size
        self.window_step = window_step
        self.device =device

    def fit(self, train_dataloader):
        n_batches, n_features, n_time = train_dataloader.Y_windows.shape

        # Each row is one timestep's full multivariate feature vector (every
        # sensor at that instant), not a single flattened scalar -- this is
        # what lets CBLOF's k-means actually find clusters in the
        # n_features-dimensional sensor space (as intended) instead of a
        # pooled 1-D value that erases all cross-feature structure.
        Y_windows = train_dataloader.Y_windows.permute(0, 2, 1).reshape(-1, n_features)

        self.model.fit(X=Y_windows)

    def forward(self, input):
        Y = input['Y']
        n_batches, n_features, n_time = Y.shape

        Y_np = Y.numpy()
        Y_points = Y.permute(0, 2, 1).reshape(-1, n_features).numpy()  # (n_batches*n_time, n_features)
        t_Y_score = self.model.decision_function(X=Y_points)
        t_Y_score_mean = t_Y_score.mean()
        if t_Y_score_mean < 1 :
            mult = 1 / t_Y_score_mean
        else:
            mult = 1.0

        t_Y_score[np.isnan(t_Y_score)]=1.1
        t_Y_score = t_Y_score * mult
        t_Y_score[np.isnan(t_Y_score)]=1.1
        t_Y_score = np.array([abs(i)for i in t_Y_score])
        t_Y_score[t_Y_score > 1.5] = 1.5
        # One score per timestep, broadcast across that timestep's features.
        t_Y_score = t_Y_score.reshape(n_batches, 1, n_time)
        Y_hat = Y_np * t_Y_score

        return input['Y'], t.from_numpy(Y_hat), input['mask']

    def training_step(self, input):

        Y, Y_hat, mask = self.forward(input=input)

        loss = t.mean((mask * (Y - Y_hat)) ** 2)

        return loss

    def eval_step(self, x):
        self.model.eval()
        loss = self.training_step(x)
        return loss

    def window_anomaly_score(self, input, return_detail: bool = False):
        Y = input['Y']
        mask = input['mask']
        n_batches, n_features, n_time = Y.shape

        Y_points = Y.permute(0, 2, 1).reshape(-1, n_features).numpy()
        raw_score = self.model.decision_function(X=Y_points)

        # Normalize against this detector's own training-score range instead
        # of the old per-batch mean-rescale hack, which only corrected
        # batches whose mean fell below 1.
        train_scores = np.asarray(self.model.decision_scores_)
        train_min, train_max = train_scores.min(), train_scores.max()
        denom = max(train_max - train_min, 1e-8)
        norm_score = np.clip((raw_score - train_min) / denom, 0.0, None)
        norm_score = np.nan_to_num(norm_score, nan=1.2)

        anomaly_score = t.from_numpy(norm_score.reshape(n_batches, 1, n_time)).float()
        anomaly_score = anomaly_score.expand(n_batches, n_features, n_time) * mask

        if return_detail:
            return anomaly_score
        else:
            return t.mean(anomaly_score, dim=0)

    def final_anomaly_score(self, input, return_detail: bool = False):

        # Average anomaly score for each feature per timestamp
        anomaly_scores = de_unfold(windows=input, window_step=self.window_step)

        if return_detail:
            return anomaly_scores
        else:
            anomaly_scores = t.mean(anomaly_scores, dim=0)
            return anomaly_scores








