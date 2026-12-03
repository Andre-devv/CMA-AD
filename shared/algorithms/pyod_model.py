import importlib
import pkgutil

import pyod.models as pyod_models
from shared.algorithms.base_model import PyMADModel
import torch as t
from shared.utils.utils import de_unfold
import numpy as np


# this is Stochastic Outlier Selection class
def get_all_module_names(library):
    module_names = []
    for _, module_name, _ in pkgutil.walk_packages(library.__path__, prefix=library.__name__ + '.'):
        module_names.append(module_name)
    return module_names


def create_model(model_name, all_pyod_modules, **kwargs):
    # Match module names ignoring case and underscores, since some pyod
    # modules are snake_case (e.g. `auto_encoder`) while the id we're given
    # may be CamelCase (`AutoEncoder`) with no underscore at all.
    query = model_name.lower().replace('_', '')
    module_name = next(
        (m for m in all_pyod_modules if m.rsplit('.', 1)[-1].replace('_', '') == query),
        None)
    if module_name is None:
        raise ValueError(f"Invalid model name: {model_name}")
    try:
        module = importlib.import_module(module_name)
        # pyod class names are not all upper-case (e.g. module `iforest`
        # exposes class `IForest`, not `IFOREST`). Try the upper-case name
        # first for backward compatibility, then fall back to a
        # case/underscore-insensitive match so mixed-case and snake_case
        # module/class pairs (e.g. `auto_encoder` -> `AutoEncoder`) resolve too.
        try:
            model_class = getattr(module, model_name.upper())
        except AttributeError:
            match = next((getattr(module, c) for c in dir(module)
                          if c.lower().replace('_', '') == query), None)
            if match is None:
                raise
            model_class = match
        try:
            # Instantiate the model class with kwargs
            return model_class(**kwargs)
        except TypeError as e:
            raise ValueError(f"Error instantiating model {model_name} with provided arguments: {e}")
    except AttributeError as e:
        raise ValueError(f"Model class {model_name} not found in {module_name}: {e}")


class PyodModel(PyMADModel):

    def __init__(self, model_name: str, window_size=1, window_step=1, contamination=0.1, device=None,
                 **extra_model_kwargs):
        '''

        :param window_size:
        :param window_step:
        :param contamination:contaminationfloat in (0., 0.5), optional (default=0.1)
            The amount of contamination of the data set, i.e. the proportion of outliers in the data set. Used when fitting to define the threshold on the decision function.
        :param device:
        :param extra_model_kwargs: architecture-specific pyod constructor
            kwargs beyond contamination (e.g. IForest's n_estimators, HBOS's
            n_bins, AutoEncoder's epoch_num) -- forwarded as-is, so passing
            one that a given model_name's pyod class doesn't accept raises
            the same TypeError create_model already raises for bad kwargs.
            Empty by default, so every existing contamination-only call site
            is unaffected.
        '''
        super(PyodModel, self).__init__()

        self.contamination = contamination
        pyod_modules = get_all_module_names(pyod_models)
        self.model = create_model(model_name, all_pyod_modules=pyod_modules, contamination=self.contamination,
                                   **extra_model_kwargs)
        self.window_size = window_size
        self.window_step = window_step
        self.device = device

    def fit(self, train_dataloader):
        n_batches, n_features, n_time = train_dataloader.Y_windows.shape

        # Each row is one timestep's full multivariate feature vector (every
        # sensor at that instant), not a single flattened scalar -- this is
        # what lets the wrapped pyod model actually score in the
        # n_features-dimensional sensor space instead of a pooled 1-D value
        # that erases all cross-feature structure.
        Y_windows = train_dataloader.Y_windows.permute(0, 2, 1).reshape(-1, n_features)

        self.model.fit(X=Y_windows)

    def forward(self, input):
        Y = input['Y']
        n_batches, n_features, n_time = Y.shape

        Y_np = Y.numpy()
        Y_points = Y.permute(0, 2, 1).reshape(-1, n_features).numpy()  # (n_batches*n_time, n_features)
        t_Y_score = self.model.decision_function(X=Y_points)
        t_Y_score[np.isnan(t_Y_score)] = 1.1
        t_Y_score = np.array([abs(i) for i in t_Y_score])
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

        # Normalize by the detector's own training-score range (pyod score
        # scales differ widely: IForest about -0.2..0.2, HBOS about 3..10).
        # No upper cap, which would tie all scores beyond the training range.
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
