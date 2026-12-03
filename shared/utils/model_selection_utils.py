#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

from typing import Tuple, Union, List
import numpy as np
import torch as t
from tqdm import tqdm, trange
from copy import deepcopy
import pandas as pd
from sklearn.model_selection import ParameterGrid

from shared.loaders.loader import Loader
from shared.datasets.dataset import Dataset, Entity
from shared.algorithms.base_model import PyMADModel
from shared.model_selection.inject_anomalies import InjectAnomalies
from shared.utils.utils import de_unfold
from shared.model_training.hyperparameter_grids import *
from shared.model_selection.anomaly_parameters import ANOMALY_PARAM_GRID


# Functions to predict Y_hat given a model


def predict(batch: dict, model_name: str,
            model: PyMADModel) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Given a model and an input batch (Y), use the model to predict Y_hat.

    Parameters
    ----------
    batch: dict
        Input batch
    model_name: str
        Name of the model to use for prediction
    """
    model_type = model_name.split('_')[0]

    if model_type == 'RNN':
        return _predict_rnn(batch, model)
    elif model_type == 'NN':
        return _predict_nn(batch, model)
    elif model_type == 'RM':
        return _predict_rm(batch, model)
    elif model_type == 'LOF':
        return _predict_lof(batch, model)
    elif model_type == 'CBLOF':
        return _predict_cblof(batch, model)
    else:
        return _predict_pyod(batch, model)


# Functions to compute observations necessary to compute ranking metrics


def evaluate_model(data: Union[Dataset, Entity],
                   model: PyMADModel,
                   model_name: str,
                   padding_type: str = 'right',
                   eval_batch_size: int = 128) -> dict:
    """Compute observations necessary to evaluate a model on a given dataset.

    Description
    -----------
    This function computes predicted anomaly scores of an entity (entity scores),
    Y_hat (the predicted values of the entity) and Y_sigma. Y_sigma is NaN in most
    cases except in the case of LSTM-VAE. These observations are useful for two
    classes of metrics, names forecasting error and cetrality.

    Parameters
    ----------
    data:Union[Dataset, Entity]
        Dataset to evaluate the model on.

    model:PyMADModel
        Model

    model_name:str
        Name of the model.

    padding_type:str='right',
        Padding type. By default, 'right'.

    eval_batch_size:int=32
        Evaluation batch size. By default, 32.

    Returns
    ---------
    PREDICTIONS: dict
        The prediction dictionary comprises of entity_scores, Y, Y_hat, Y_sigma, mask and anomaly_labels.
    """

    anomaly_labels = data.entities[0].labels

    # Handle adaptive window_size/window_step for -1 (whole-series) models:
    # RM, RNN, CHRONOS, TIMESFM. window_step must resolve to the full
    # window_size -- these detectors assert n_batches == 1 (one window
    # covering the entire series). window_size // 4 produced 4 overlapping
    # windows instead, crashing that assertion for any model not covered by
    # the eval_batch_size=1 safety net below.
    model_window_size = model.window_size if model.window_size > 0 else data.entities[0].Y.shape[1]
    model_window_step = model.window_step if model.window_step > 0 else model_window_size

    # In the online phase, data may be a window subset shorter than labels -- trim to match.
    data_length = data.entities[0].Y.shape[1]

    if isinstance(anomaly_labels, t.Tensor):
        anomaly_labels = anomaly_labels.detach().cpu().numpy()
    if anomaly_labels.ndim == 1:
        anomaly_labels = anomaly_labels[np.newaxis, :]

    if anomaly_labels.shape[1] > data_length:
        # Trim labels to match the data window
        anomaly_labels = anomaly_labels[:, :data_length]

    # CRITICAL FIX: Use model-specific batch size for models like RNN/RM that require batch_size=1
    model_type = model_name.split('_')[0]
    if model_type in ('RNN', 'RM', 'CHRONOS', 'TIMESFM'):
        # Whole-series (-1) convention detectors assert batch_size == 1.
        eval_batch_size = 1
    
    dataloader = Loader(dataset=data,
                        batch_size=eval_batch_size,
                        window_size=model_window_size,
                        window_step=model_window_step,
                        shuffle=False,
                        padding_type=padding_type,
                        sample_with_replace=False,
                        verbose=False,
                        mask_position='None',
                        n_masked_timesteps=0)

    if model.window_size == -1:
        window_size = data.entities[0].Y.shape[1]
    else:
        window_size = model.window_size
    
    # Use the same value we calculated for the dataloader
    window_size = model_window_size

    entity_scores = t.zeros((len(dataloader), data.n_features, window_size))

    n_features = data.n_features

    Y = np.zeros((len(dataloader), n_features, window_size))
    Y_hat = np.zeros((len(dataloader), n_features, window_size))
    Y_sigma = np.zeros((len(dataloader), n_features, window_size))
    mask = np.zeros((len(dataloader), n_features, window_size))

    step = 0
    for batch in dataloader:
        batch_size, n_features, window_size = batch['Y'].shape
        # Entity anomaly scores to compute PR-AUC and Centrality
        batch_anomaly_score = model.window_anomaly_score(input=batch,
                                                         return_detail=True)
        entity_scores[step:(step + batch_size), :, :] = batch_anomaly_score

        # Forecasting Error
        Y_b, Y_hat_b, Y_sigma_b, mask_b = predict(batch, model_name, model)
        Y[step:(step + batch_size), :, :] = Y_b
        Y_hat[step:(step + batch_size), :, :] = Y_hat_b
        Y_sigma[step:(step + batch_size), :, :] = Y_sigma_b
        mask[step:(step + batch_size), :, :] = mask_b

        step += batch_size

    # Final Anomaly Scores and forecasts. Models with window_step=-1 (e.g.
    # RNN/RM) de-unfold internally using self.window_step -- temporarily
    # resolve it to model_window_step (the step actually used above) so the
    # reconstructed length matches anomaly_labels, then restore it so a
    # shared model instance still re-resolves correctly next call.
    _orig_model_window_step = model.window_step
    model.window_step = model_window_step
    try:
        entity_scores = model.final_anomaly_score(
            input=entity_scores, return_detail=False
        )  # return_detail = False averages the anomaly scores across features.
    finally:
        model.window_step = _orig_model_window_step
    entity_scores = entity_scores.detach().cpu().numpy()

    Y_hat = de_unfold(windows=Y_hat, window_step=model_window_step)
    Y = de_unfold(windows=Y, window_step=model_window_step)
    Y_sigma = de_unfold(windows=Y_sigma, window_step=model_window_step)
    mask = de_unfold(windows=mask, window_step=model_window_step)

    # Remove extra padding from Anomaly Scores and forecasts
    entity_scores = _adjust_scores_with_padding(
        scores=entity_scores,
        padding_size=dataloader.padding_size,
        padding_type=padding_type)

    Y_hat = _adjust_scores_with_padding(scores=Y_hat,
                                        padding_size=dataloader.padding_size,
                                        padding_type=padding_type)
    Y = _adjust_scores_with_padding(scores=Y,
                                    padding_size=dataloader.padding_size,
                                    padding_type=padding_type)
    Y_sigma = _adjust_scores_with_padding(scores=Y_sigma,
                                          padding_size=dataloader.padding_size,
                                          padding_type=padding_type)
    mask = _adjust_scores_with_padding(scores=mask,
                                       padding_size=dataloader.padding_size,
                                       padding_type=padding_type)

    # Clean entity_scores to handle inf/nan values that may come from models
    entity_scores = np.nan_to_num(entity_scores, nan=0.0, posinf=1.0, neginf=0.0)
    Y_hat = np.nan_to_num(Y_hat, nan=0.0, posinf=1e10, neginf=-1e10)
    Y_sigma = np.nan_to_num(Y_sigma, nan=0.0, posinf=1e10, neginf=0.0)

    # anomaly_labels are ground truth and were never padded, so (unlike
    # entity_scores) they need no padding adjustment -- used as-is.
    if isinstance(anomaly_labels, t.Tensor):
        anomaly_labels = anomaly_labels.detach().cpu().numpy()
    if anomaly_labels.ndim == 1:
        anomaly_labels = anomaly_labels[np.newaxis, :]
    anomaly_labels_adjusted = anomaly_labels
    if isinstance(anomaly_labels_adjusted, t.Tensor):
        anomaly_labels_adjusted = anomaly_labels_adjusted.detach().cpu().numpy()

    if entity_scores.shape[-1] != anomaly_labels_adjusted.shape[-1]:
        from loguru import logger
        logger.error(
            f"Shape mismatch after processing: entity_scores={entity_scores.shape}, "
            f"anomaly_labels_adjusted={anomaly_labels_adjusted.shape}. "
            f"This should not happen after the fix!"
        )
        raise ValueError(
            f"Shape mismatch: entity_scores has length {entity_scores.shape[-1]}, "
            f"but anomaly_labels_adjusted has length {anomaly_labels_adjusted.shape[-1]}"
        )

    return {
        'entity_scores': entity_scores,
        'Y': Y,
        'Y_hat': Y_hat,
        'Y_sigma': Y_sigma,
        'mask': mask,
        'anomaly_labels': anomaly_labels_adjusted
    }


def evaluate_model_synthetic_anomalies(data: Union[Dataset, Entity],
                                       model: PyMADModel,
                                       model_name: str,
                                       padding_type: str = 'right',
                                       eval_batch_size: int = 128,
                                       n_repeats: int = 3,
                                       random_states: List[int] = [0, 1, 2],
                                       max_window_size: int = 128,
                                       min_window_size: int = 8,
                                       inject_abn_list: list = []) -> dict:
    """Compute observations necessary to evaluate a model on a given dataset with synthetic anomalies injected.

    Description
    -----------
    This function injects synthetic anomalies to the data and computes
    predicted anomaly scores (entity scores). These observations
    are useful to evaluate performance of a model on synthetic anomalies.

    Parameters
    ----------
    data:Union[Dataset, Entity]
        Dataset to evaluate the model on. If a dataset object is given,
        we assume that it has a single entity.

    model:PyMADModel
        Model

    model_name:str
        Name of the model.

    padding_type:str='right'
        Padding type. By default, 'right'.

    eval_batch_size:int=32
        Evaluation batch size. By default, 32.

    n_repeats:int=3
        Number of indepent anomaly injection trials of each anomaly type. By default n_repeats=3.

    random_states:List[int]=[0, 1, 2]
        Random seed for each trial. Constrols the anomaly injection.

    max_window_size: int
        Maximum window size of injected anomaly

    min_window_size: int
        Miniumum window size of injected anomaly

    Returns
    ---------
    PREDICTIONS: dict
        The prediction dictionary comprises of entity_scores, Y (anomalous Y) and 
        anomalous scores returned by the anomaly injection algorithm. 
    """
    # ANOMALY_TYPES = list(ANOMALY_PARAM_GRID.keys())
    ANOMALY_TYPES = inject_abn_list
    original_data = deepcopy(data)
    PREDICTIONS = {}

    for anomaly_type in ANOMALY_TYPES:
        # We'll create a single long time-series for each anomaly type (including multiple repetitions and hyper-parameters)

        # Start with a clean slate (the original data)
        data = deepcopy(original_data)
        T = data.entities[0].Y
        data_std = max(np.std(T), 0.01)

        T_a_concatenated = []
        anomaly_sizes_concatenated = []
        anomaly_labels_concatenated = []

        for i in trange(n_repeats):
            # Create an anomaly object for each random seed for each unique repetition
            anomaly_obj = InjectAnomalies(random_state=random_states[i],
                                          verbose=False,
                                          max_window_size=max_window_size,
                                          min_window_size=min_window_size)
            for anomaly_params in list(
                    ParameterGrid(ANOMALY_PARAM_GRID[anomaly_type])):
                anomaly_params['T'] = T
                anomaly_params['scale'] = anomaly_params['scale'] * data_std
                anomaly_type = anomaly_params['anomaly_type']

                # Inject synthetic anomalies to the data
                T_a, anomaly_sizes, anomaly_labels = anomaly_obj.inject_anomalies(
                    **anomaly_params)
                anomaly_sizes = anomaly_sizes / data_std

                T_a_concatenated.append(T_a)
                anomaly_sizes_concatenated.append(anomaly_sizes)
                anomaly_labels_concatenated.append(anomaly_labels)

        T_a_concatenated = np.concatenate(T_a_concatenated, axis=1)
        anomaly_sizes_concatenated = np.concatenate(anomaly_sizes_concatenated,
                                                    axis=0)
        anomaly_labels_concatenated = np.concatenate(
            anomaly_labels_concatenated, axis=0)

        data.entities[0].Y = T_a_concatenated
        data.entities[0].n_time = T_a_concatenated.shape[1]
        data.entities[0].mask = np.ones((T_a_concatenated.shape))
        data.total_time = T_a_concatenated.shape[1]

        # Evaluate each model on the long time series
        if model.window_size == -1:
            window_size = data.entities[0].Y.shape[1]
        else:
            window_size = model.window_size

        dataloader = Loader(dataset=data,
                            batch_size=eval_batch_size,
                            window_size=model.window_size,
                            window_step=model.window_step,
                            shuffle=False,
                            padding_type=padding_type,
                            sample_with_replace=False,
                            verbose=True,
                            mask_position='None',
                            n_masked_timesteps=0)

        entity_scores = t.zeros(
            (len(dataloader), data.n_features, window_size))

        step = 0
        for batch in dataloader:
            batch_size, _, _ = batch['Y'].shape
            batch_anomaly_score = model.window_anomaly_score(
                input=batch, return_detail=True)
            entity_scores[step:(step + batch_size), :, :] = batch_anomaly_score
            step += batch_size

        # Final Anomaly Scores
        entity_scores = model.final_anomaly_score(
            input=entity_scores, return_detail=False
        )  # return_detail = False averages the anomaly scores across features.
        entity_scores = entity_scores.detach().cpu().numpy()

        # Remove extra padding from Anomaly Scores
        entity_scores = _adjust_scores_with_padding(
            scores=entity_scores,
            padding_size=dataloader.padding_size,
            padding_type=padding_type)

        PREDICTIONS[
            f'anomalysizes_type_{anomaly_type}'] = anomaly_sizes_concatenated
        PREDICTIONS[
            f'anomalylabels_type_{anomaly_type}'] = anomaly_labels_concatenated
        PREDICTIONS[f'entityscores_type_{anomaly_type}'] = entity_scores
        PREDICTIONS[f'Ta_type_{anomaly_type}'] = T_a_concatenated

    return PREDICTIONS


# Helper functions


def rank_models(
        models_performance_matrix: pd.DataFrame
) -> Tuple[np.ndarray, np.ndarray]:
    # If the value is lower for a model, the model is better
    LOWER_BETTER = ['MAE', 'MSE', 'SMAPE', 'MAPE', 'CENTRALITY', 'best_spd_delay', 'CDI']
    # If the value is higher for a model, the model is better
    HIGHER_BETTER = ['LIKELIHOOD', 'SYNTHETIC', 'PR-AUC', 'Best F-1', 'VUS', 'MutualInformation']

    METRIC_NAMES = [i.split('_')[0] for i in models_performance_matrix.columns]
    SORT_DIRECTION = []
    for mn in METRIC_NAMES:
        if mn in HIGHER_BETTER:
            SORT_DIRECTION.append('Desc')
        elif mn in LOWER_BETTER:
            SORT_DIRECTION.append('Asc')
        else:
            print(f'Name {mn}')
            raise ValueError('Undefined metric sort direction.')

    ranks = np.zeros(models_performance_matrix.shape).T
    for i, metric_name in enumerate(models_performance_matrix.columns):
        if SORT_DIRECTION[i] == 'Asc':
            ranks[i, :] = np.argsort(
                models_performance_matrix.loc[:, metric_name].to_numpy())
        elif SORT_DIRECTION[i] == 'Desc':
            ranks[i, :] = np.argsort(
                -models_performance_matrix.loc[:, metric_name].to_numpy())
    rank_prauc = ranks[0, :]  # Rank based on PR-AUC
    rank_f1 = ranks[1, :]  # Rank based on F-1
    rank_vus = ranks[2, :]  # Rank based on VUS
    ranks_by_metrics = ranks[3:, ]  # Ranks
    return ranks_by_metrics, rank_prauc, rank_f1, rank_vus


def get_eval_batchsizes(model_name: str) -> int:
    """Return evaluation batch sizes of algorithm
    """
    _VALID_MODEL_NAMES = ['RNN', 'MD', 'RM',
                          'NN', 'LOF', 'CBLOF']  # TODO: Should be stored somewhere centrally

    model_type = model_name.split('_')[0]

    if model_type == 'RNN':
        return RNN_TRAIN_PARAM_GRID['eval_batch_size'][0]
    elif model_type == 'NN':
        return NN_TRAIN_PARAM_GRID['eval_batch_size'][0]
    elif model_type == 'RM':
        return RM_TRAIN_PARAM_GRID['eval_batch_size'][0]
    elif model_type == 'LOF':
        return LOF_TRAIN_PARAM_GRID['eval_batch_size'][0]
    elif model_type == 'CBLOF':
        return CBLOF_TRAIN_PARAM_GRID['eval_batch_size'][0]
    else:
        return PYOD_TRAIN_PARAM_GRID['eval_batch_size'][0]


def _adjust_scores_with_padding(scores: np.ndarray,
                                padding_size: int = 0,
                                padding_type: str = 'right'):
    if scores.ndim == 1: scores = scores[None, :]

    if (padding_type == 'right') and (padding_size > 0):
        scores = scores[:, :-padding_size]
    elif (padding_type == 'left') and (padding_size > 0):
        scores = scores[:, padding_size:]
    return scores


# Helper prediction functions for predict


def _predict_base(batch, model):
    Y, Y_hat, mask = model.forward(batch)
    if isinstance(Y, t.Tensor): Y = Y.detach().cpu().numpy()
    if isinstance(Y_hat, t.Tensor): Y_hat = Y_hat.detach().cpu().numpy()
    if isinstance(mask, t.Tensor): mask = mask.detach().cpu().numpy()
    Y_sigma = np.nan * np.ones(batch['Y'].shape)
    return Y, Y_hat, Y_sigma, mask


def _predict_nn(batch, model):
    return _predict_base(batch, model)


def _predict_rm(batch, model):
    return _predict_base(batch, model)


def _predict_lof(batch, model):
    return _predict_base(batch, model)


def _predict_pyod(batch, model):
    return _predict_base(batch, model)


def _predict_cblof(batch, model):
    return _predict_base(batch, model)


def _predict_rnn(batch, model):
    batch_size, n_features, window_size = batch['Y'].shape
    Y, Y_hat, mask = model.forward(batch)
    Y, Y_hat, mask = Y.detach().cpu().numpy(), Y_hat.detach().cpu().numpy(
    ), mask.detach().cpu().numpy()
    Y = Y.reshape(n_features, -1)[:, :window_size]  # to [n_features, n_time]
    Y_hat = Y_hat.reshape(n_features,
                          -1)[:, :window_size]  # to [n_features, n_time]
    mask = mask.reshape(n_features,
                        -1)[:, :window_size]  # to [n_features, n_time]

    # Add mask dimension
    Y = Y[None, :, :]
    Y_hat = Y_hat[None, :, :]
    mask = mask[None, :, :]

    Y_sigma = np.nan * np.ones(batch['Y'].shape)
    return Y, Y_hat, Y_sigma, mask
