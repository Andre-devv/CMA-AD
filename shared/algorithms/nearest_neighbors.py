import torch as t
from sklearn.neighbors import NearestNeighbors as NN
from shared.algorithms.base_model import PyMADModel
from shared.utils.utils import de_unfold

class NearestNeighbors(PyMADModel):
    def __init__(self, n_neighbors, window_size=1, window_step=1, metric='minkowski'):

        self.n_neighbors = n_neighbors
        self.window_size = window_size
        self.window_step = window_step
        self.metric = metric

        # ball_tree supports minkowski/manhattan but not cosine (sklearn
        # raises ValueError for it) -- brute is exact for every metric, at
        # the cost of O(n) query time instead of ball_tree's O(log n). Only
        # switches for the metrics that actually need it, so the default
        # (minkowski) call sites keep the exact same algorithm='ball_tree'
        # codepath as before this change.
        algorithm = 'brute' if metric == 'cosine' else 'ball_tree'
        self.model = NN(n_neighbors=n_neighbors, algorithm=algorithm, metric=metric)

        self.training_type = 'direct'
        self.device = None

    def fit(self, train_dataloader, eval_dataloader=None):
        Y_windows = train_dataloader.Y_windows.reshape(len(train_dataloader.Y_windows), -1)

        self.model.fit(X=Y_windows)

    def forward(self, input):
        Y_windows = input['Y']
        batch_size, n_features, _ = Y_windows.shape

        # Flatten window
        Y_windows =  Y_windows.reshape(batch_size, -1)

        # Compute distances to train windows
        _, indices = self.model.kneighbors(Y_windows)
        
        Y_hat = self.model._fit_X[indices].mean(axis=1).reshape((batch_size, n_features, -1))
        return input['Y'], t.from_numpy(Y_hat), input['mask']

    def window_anomaly_score(self, input, return_detail):

        Y_windows = input['Y']
        batch_size, n_features, _ = Y_windows.shape

        # Flatten window
        Y_windows =  Y_windows.reshape(batch_size, -1)

        # Compute distances to train windows
        distances, _ = self.model.kneighbors(Y_windows)
        scores = distances.mean(axis=1)

        # Broadcast scores to n_features and window_size
        if return_detail:
            scores = t.ones((batch_size, n_features, self.window_size))*scores[:, None, None]

        return scores

    def final_anomaly_score(self, input, return_detail: bool=False):
        
        # Average anomaly score for each feature per timestamp
        anomaly_scores = de_unfold(windows=t.Tensor(input), window_step=self.window_step)

        if return_detail:
            return anomaly_scores
        else:
            anomaly_scores = t.mean(anomaly_scores, dim=0)
            return anomaly_scores 

    def eval(self):
        pass