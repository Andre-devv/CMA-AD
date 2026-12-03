#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

#######################################
# Running Mean Model hyper-parameter grid
#######################################

RM_TRAIN_PARAM_GRID = {
    'output_dir': [r'/output'],
    'overwrite_output_dir': [True],
    'seed': [1],
    'eval_batch_size': [1],
}

RM_PARAM_GRID = {
    'window_size': [-1],  # Works with the entire time series 
    'window_step': [-1],
    'running_window_size': [4, 16, 64],
    'device': [None]
}


#######################################
# Nearest Neighbours model hyper-parameter grid
#######################################

NN_TRAIN_PARAM_GRID = {
    'output_dir': [r'/output'],
    'overwrite_output_dir': [True],
    'seed': [1],
    'eval_batch_size': [128],
}

NN_PARAM_GRID = {
    'window_size': [64],
    'window_step': [64],
    'n_neighbors': [1, 3, 5]
}

#######################################
# RNN model hyper-parameter grid
#######################################

RNN_TRAIN_PARAM_GRID = {
    'output_dir': [r'/output'],
    'overwrite_output_dir': [True],
    'train_batch_size': [1],
    'learning_rate': [0.01],
    'seed': [1],
    'max_steps': [100],
    'eval_batch_size': [1],
}

RNN_PARAM_GRID = {
    'window_size': [-1],
    'window_step': [-1],
    'input_size': [32],
    'output_size': [8],
    'sample_freq': [8],
    'n_t': [0],
    'cell_type': ['LSTM'],
    'dilations': [[[1, 2], [4, 8]]],
    'state_hsize': [64, 128, 256],
    'add_nl_layer': [False],
    'random_seed': [1],
    'device': [None]
}

#######################################
# LOF model hyper-parameter grid
#######################################


LOF_TRAIN_PARAM_GRID = {
    'output_dir': [r'/output'],
    'overwrite_output_dir': [True],
    'seed': [1],
    'eval_batch_size': [128],
}

LOF_PARAM_GRID = {
    'window_size': [64],
    'window_step': [64],
    'contamination':[0.1,0.15,0.2,0.25],
    'device': [None]
}


#######################################
# PYOD model hyper-parameter grid
#######################################


PYOD_TRAIN_PARAM_GRID = {
    'output_dir': [r'/output'],
    'overwrite_output_dir': [True],
    'seed': [1],
    'eval_batch_size': [128],
}

PYOD_PARAM_GRID = {
    'window_size': [64],
    'window_step': [64],
    'contamination':[0.1,0.15,0.2,0.25],
    'device': [None]
}

#######################################
# CBLOF model hyper-parameter grid
#######################################


CBLOF_TRAIN_PARAM_GRID = {
    'output_dir': [r'/output'],
    'overwrite_output_dir': [True],
    'seed': [1],
    'eval_batch_size': [128],
}

CBLOF_PARAM_GRID = {
    'window_size': [64],
    'window_step': [64],
    'contamination':[0.1,0.15,0.2,0.25],
    'device': [None]
}


#######################################
# Small-window variants (window 16 and 32)
#######################################
# UCR-Ind anomalies are only about 10-96 raw samples wide, comparable to the
# window of 64 used above. These grids add window_size/window_step 16 and 32
# with contamination 0.1.
#
# They are appended after the base grids: train.py names instances by grid
# position, so the base grid order must not change. Indices:
# LOF/CBLOF/IFOREST/HBOS/AUTOENCODER -> _5 (16), _6 (32); KNN -> _4, _5.
#
# One dict per window value, so ParameterGrid does not cross (16, 32) pairs.

LOF_SMALLWIN_PARAM_GRID = [
    {'window_size': [16], 'window_step': [16], 'contamination': [0.1], 'device': [None]},
    {'window_size': [32], 'window_step': [32], 'contamination': [0.1], 'device': [None]},
]

CBLOF_SMALLWIN_PARAM_GRID = [
    {'window_size': [16], 'window_step': [16], 'contamination': [0.1], 'device': [None]},
    {'window_size': [32], 'window_step': [32], 'contamination': [0.1], 'device': [None]},
]

# Shared by IFOREST/HBOS/AUTOENCODER, same as PYOD_PARAM_GRID above.
PYOD_SMALLWIN_PARAM_GRID = [
    {'window_size': [16], 'window_step': [16], 'contamination': [0.1], 'device': [None]},
    {'window_size': [32], 'window_step': [32], 'contamination': [0.1], 'device': [None]},
]

# n_neighbors held at NN_PARAM_GRID's KNN_1 value (1).
NN_SMALLWIN_PARAM_GRID = [
    {'window_size': [16], 'window_step': [16], 'n_neighbors': [1]},
    {'window_size': [32], 'window_step': [32], 'n_neighbors': [1]},
]

#######################################
# Hyperparameter ablation variants
#######################################
# Each block changes one hyperparameter of the _1 configuration, with window 64.
# Appended after the small-window grids. Indices:
# LOF/CBLOF/IFOREST/HBOS/AUTOENCODER -> _7, _8; KNN -> _6, _7; RNN -> _4, _5.
# RM has no variant (running_window_size is already swept).

# LOF -- n_neighbors (pyod default 20).
LOF_ABLATION_PARAM_GRID = [
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_neighbors': [10], 'device': [None]},
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_neighbors': [40], 'device': [None]},
]

# CBLOF -- n_clusters (pyod default 8).
CBLOF_ABLATION_PARAM_GRID = [
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_clusters': [4], 'device': [None]},
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_clusters': [16], 'device': [None]},
]

# IFOREST: n_estimators (pyod default 100). Appended only for IFOREST.
IFOREST_ABLATION_PARAM_GRID = [
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_estimators': [50], 'device': [None]},
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_estimators': [200], 'device': [None]},
]

# HBOS -- n_bins (pyod default 10). Same isolation as IFOREST's above.
HBOS_ABLATION_PARAM_GRID = [
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_bins': [5], 'device': [None]},
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'n_bins': [20], 'device': [None]},
]

# AUTOENCODER -- epoch_num (pyod default 10). Same isolation as IFOREST's above.
AUTOENCODER_ABLATION_PARAM_GRID = [
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'epoch_num': [30], 'device': [None]},
    {'window_size': [64], 'window_step': [64], 'contamination': [0.1], 'epoch_num': [50], 'device': [None]},
]

# KNN: distance metric (sklearn default 'minkowski'), n_neighbors 1.
# 'cosine' uses the brute-force index (see nearest_neighbors.py).
NN_ABLATION_PARAM_GRID = [
    {'window_size': [64], 'window_step': [64], 'n_neighbors': [1], 'metric': ['manhattan']},
    {'window_size': [64], 'window_step': [64], 'n_neighbors': [1], 'metric': ['cosine']},
]

# RNN: max_steps (default 100), state_hsize 64. max_steps is a training
# parameter, so these are (train_params, model_params) pairs.
RNN_ABLATION_PAIRS = [
    (
        {'output_dir': '/output', 'overwrite_output_dir': True, 'train_batch_size': 1,
         'learning_rate': 0.01, 'seed': 1, 'max_steps': 300, 'eval_batch_size': 1},
        {'window_size': -1, 'window_step': -1, 'input_size': 32, 'output_size': 8,
         'sample_freq': 8, 'n_t': 0, 'cell_type': 'LSTM', 'dilations': [[1, 2], [4, 8]],
         'state_hsize': 64, 'add_nl_layer': False, 'random_seed': 1, 'device': None},
    ),
    (
        {'output_dir': '/output', 'overwrite_output_dir': True, 'train_batch_size': 1,
         'learning_rate': 0.01, 'seed': 1, 'max_steps': 500, 'eval_batch_size': 1},
        {'window_size': -1, 'window_step': -1, 'input_size': 32, 'output_size': 8,
         'sample_freq': 8, 'n_t': 0, 'cell_type': 'LSTM', 'dilations': [[1, 2], [4, 8]],
         'state_hsize': 64, 'add_nl_layer': False, 'random_seed': 1, 'device': None},
    ),
]
