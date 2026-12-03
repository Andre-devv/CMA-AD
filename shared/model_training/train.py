#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

#######################################
# Script to train algorithm on a dataset of entities
#######################################
import json
from typing import List, Union, Optional
from sklearn.model_selection import ParameterGrid
import os
from tqdm import tqdm
from loguru import logger
import numpy as np
import torch as t
from shared.algorithms.pyod_model import PyodModel
from .hyperparameter_grids import *  # RM_PARAM_GRID, RM_TRAIN_PARAM_GRID, NN_PARAM_GRID, NN_TRAIN_PARAM_GRID, RNN_TRAIN_PARAM_GRID, RNN_PARAM_GRID
from shared.model_training.training_args import TrainingArguments
from shared.model_training.trainer import Trainer
import matplotlib
matplotlib.use('Agg')  # Non-interactive backend
import matplotlib.pyplot as plt
from shared.utils.logger import Logger
from shared.datasets.load import load_data
from shared.datasets.dataset import Dataset, Entity
from shared.loaders.loader import Loader
# Detector algorithm imports
from shared.algorithms.rnn import RNN
from shared.algorithms.nearest_neighbors import NearestNeighbors
from shared.algorithms.running_mean import RunningMean
from shared.algorithms.lof import TsadLof
from shared.algorithms.cblof import TsadCblof

class TrainModels(object):
    """Class to pre-train algorithm on a dataset/entity.
    
    Parameters
    ----------
    dataset: str
        Name of dataset in which the entity belongs. 
    entity: str
        Multivariate timeseries entity on which we need to evaluate performance of algorithm.

    downsampling: int

    root_dir: str
        Dataset directory
    batch_size: int 
        Batch size for evaluation
    training_size: float
        Percentage of training data to use for training algorithm.
    overwrite: bool
        Whether to re-train existing algorithm.
    verbose: bool
        Controls verbosity
    save_dir: str
        Directory to save the trained algorithm.
    thesis_pool_only: bool
        Train only the first configuration of each architecture's grid, i.e.
        the ten detectors LOF_1 ... MCD_1 of the thesis pool (default). False
        trains every hyperparameter variant (_2, _3, ...), which the thesis
        does not use.
    """

    def __init__(self,
                 dataset:str='anomaly_archive',
                 entity:str='233_UCR_Anomaly_mit14157longtermecg',
                 algorithm_list:list[str]=None,
                 downsampling:Optional[int]=None,
                 min_length:Optional[int]=None,
                 root_dir:str='../../datasets/',
                 training_size:float=1,
                 overwrite:bool = False,
                 verbose:bool = True,
                 save_dir:str='Mononito/trained_models',
                 thesis_pool_only:bool=True):

        if training_size > 1.0:
            raise ValueError('Training size must be <= 1.0')
        self.save_dir = save_dir
        self.thesis_pool_only = thesis_pool_only
        self.overwrite = overwrite  # Store overwrite flag

        self.img_dir = os.path.join(self.save_dir, f"{dataset}/{entity}")
        logger.info(f'self.img_dir is {self.img_dir}')
        self.verbose = verbose


        self.train_data = load_data(dataset=dataset,
                                    group='train',
                                    entities=entity,
                                    downsampling=downsampling,
                                    min_length=min_length,
                                    root_dir=root_dir,
                                    verbose=False)

        self.test_data = load_data(dataset=dataset,
                                    group='test',
                                    entities=entity,
                                    downsampling=downsampling,
                                    min_length=min_length,
                                    root_dir=root_dir,
                                    verbose=False)

        if verbose:
            print(f'Number of entities: {self.train_data.n_entities}')
            print(
                f'Using the first {training_size*100}\% of the training data to train the algorithm.'
            )

        self.overwrite = overwrite

        if training_size < 1.0:
            # Rebuild the entities so labels, mask and lengths follow the cut Y
            # (RNN and RM size their window from them).
            cut_entities = []
            for e in self.train_data.entities:
                cut = int(training_size * e.Y.shape[1])
                cut_entities.append(Entity(Y=e.Y[:, :cut], name=e.name, labels=e.labels[..., :cut],
                                           mask=e.mask[:, :cut], verbose=False))
            self.train_data = Dataset(entities=cut_entities, name=self.train_data.name, verbose=False)

        # Logger object to save the algorithm
        self.logging_obj = Logger(save_dir=self.save_dir,
                                  overwrite=self.overwrite,
                                  verbose=verbose)
        self.logging_hierarchy = [dataset, entity]

        # already selected algorithm
        self._VALID_MODEL_ARCHITECTURES = algorithm_list
        self.batch_size=8


    def _configs(self, configurations):
        """Instances are named by their position in the grid (_1 is the
        first entry), so keeping only the first entry trains exactly the
        thesis detector <ARCH>_1 under its usual name."""
        configurations = list(configurations)
        return configurations[:1] if self.thesis_pool_only else configurations

    def train_models(self, model_architectures: List[str] = 'all'):
        """Function to selected algorithm.
        """


        model_architectures = self._VALID_MODEL_ARCHITECTURES
        logger.info(f'model_architectures is {model_architectures}')



        # exist_ok: several workers may train architectures of the same entity
        # at the same time.
        os.makedirs(self.img_dir, exist_ok=True)
        vis_data_path = os.path.join(self.img_dir,'data.png')
        logger.info(f'vis_data_path is {vis_data_path}')
        self.visualization_data(_vis_data_path=vis_data_path)



        files_list = []

        for root, dirs, files in os.walk(self.img_dir):
            files_list = files
            break

        # Check existing models (based on .png files)
        exist_model_list = list(set([i.split('_')[0] for i in files_list if i.endswith('png') and not i.startswith('data')]))
        logger.info(f'exist_model_list is {exist_model_list}')
        
        # If overwrite=True, ignore existing models and retrain everything
        if self.overwrite:
            logger.info('Overwrite=True: Retraining all models regardless of existing files')
            exist_model_list = []  # Empty list = train everything
        
        self.failed_architectures = []
        for model_name in model_architectures:
            if model_name in exist_model_list:
                continue
            # if no cache train model
            if 'RNN' == model_name:
                train_call = self.train_rnn
            elif 'KNN' == model_name:
                train_call = self.train_nn
            elif 'RM' == model_name:
                train_call = self.train_rm
            elif 'LOF' == model_name:
                train_call = self.train_lof
            elif 'CBLOF' == model_name:
                train_call = self.train_cblof
            else:
                train_call = lambda: self.train_pyod(model_name)

            # A failing architecture must not stop the others for this entity.
            try:
                train_call()
            except Exception:
                logger.exception(f'{model_name} failed for '
                                 f'{self.logging_hierarchy} -- skipping it, '
                                 f'continuing with remaining architectures')
                self.failed_architectures.append(model_name)






    def visualization_data(self,_vis_data_path):
        fig, axes = plt.subplots(1, 2, sharey=True, figsize=(25, 4))
        axes[0].plot(self.train_data.entities[0].Y.flatten())
        axes[0].set_title('Train data')
        axes[1].plot(self.test_data.entities[0].Y.flatten())
        axes[1].set_title('Test data')
        plt.savefig(_vis_data_path,format='png')
        plt.clf()
        plt.close()


    def train_lof(self,batch_size=32):

        # The small-window and ablation grids are appended, so the indices of the
        # base grid stay fixed (see hyperparameter_grids.py).
        model_hyper_param_configurations = (
            list(ParameterGrid(LOF_PARAM_GRID)) + list(ParameterGrid(LOF_SMALLWIN_PARAM_GRID))
            + list(ParameterGrid(LOF_ABLATION_PARAM_GRID)))
        model_hyper_param_configurations = self._configs(model_hyper_param_configurations)
        train_hyper_param_configurations = list(
            ParameterGrid(LOF_TRAIN_PARAM_GRID))
        for train_hyper_params in tqdm(train_hyper_param_configurations):
            # The instance name is the grid position (idx + 1).
            for idx, model_hyper_params in enumerate(tqdm(model_hyper_param_configurations)):
                model = TsadLof(**model_hyper_params)

                if not self.overwrite:
                    if self.logging_obj.check_file_exists(
                            obj_class=self.logging_hierarchy,
                            obj_name=f"LOF_{idx + 1}"):
                        print(f'Model LOF_{idx + 1} already trained!')
                        continue

                dataloader = Loader(
                    dataset=self.train_data,
                    batch_size=batch_size,
                    window_size=model_hyper_params['window_size'],
                    window_step=model_hyper_params['window_step'],
                    shuffle=False,
                    padding_type='right',
                    sample_with_replace=False,
                    verbose=False,
                    mask_position='None',
                    n_masked_timesteps=0)
                model.fit(dataloader)

                img_name = f"LOF_{idx + 1}.png"
                img_path = os.path.join(self.img_dir, img_name)
                logger.info(f'img_path is {img_path} ')

                test_dataloader = Loader(
                    dataset=self.test_data,
                    batch_size=self.batch_size,
                    window_size=model_hyper_params['window_size'],
                    window_step=model_hyper_params['window_step'],
                    shuffle=False,
                    padding_type='right',
                    sample_with_replace=False,
                    verbose=False,
                    mask_position='None',
                    n_masked_timesteps=0
                )

                for batch in test_dataloader:

                    Y, Y_hat, mask = model.forward(batch)

                    Y, Y_hat, mask = Y.detach().cpu().numpy(), Y_hat.detach().cpu().numpy(), mask.detach().cpu().numpy()



                batch_num = 0
                feature_num = 0
                fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15, 4))
                axes.plot(Y[batch_num, feature_num, :].flatten(), c='darkblue', label='Y')
                axes.plot(Y_hat[batch_num, feature_num, :].flatten(), c='red', label='Y_hat')
                axes.legend(fontsize=16)
                plt.savefig(img_path, format='png')
                plt.clf()
                plt.close()

                # Save the model
                self.logging_obj.save(obj=model,
                                      obj_name=f"LOF_{idx + 1}",
                                      obj_meta={
                                          'train_hyperparameters':
                                              train_hyper_params,
                                          'model_hyperparameters':
                                              model_hyper_params
                                      },
                                      obj_class=self.logging_hierarchy)

    def train_cblof(self, batch_size=32):

        # Small-window and ablation grids appended, as for LOF.
        model_hyper_param_configurations = (
            list(ParameterGrid(CBLOF_PARAM_GRID)) + list(ParameterGrid(CBLOF_SMALLWIN_PARAM_GRID))
            + list(ParameterGrid(CBLOF_ABLATION_PARAM_GRID)))
        model_hyper_param_configurations = self._configs(model_hyper_param_configurations)
        train_hyper_param_configurations = list(
            ParameterGrid(CBLOF_TRAIN_PARAM_GRID))
        for train_hyper_params in tqdm(train_hyper_param_configurations):
            # idx, not a manually-incremented counter -- see train_lof's comment.
            for idx, model_hyper_params in enumerate(tqdm(model_hyper_param_configurations)):
                model = TsadCblof(**model_hyper_params)

                if not self.overwrite:
                    if self.logging_obj.check_file_exists(
                            obj_class=self.logging_hierarchy,
                            obj_name=f"CBLOF_{idx + 1}"):
                        print(f'Model CBLOF_{idx + 1} already trained!')
                        continue

                # CBLOF's cluster-separation heuristic can raise ValueError
                # for some (entity, n_clusters) pairs; skip that configuration.
                try:
                    dataloader = Loader(
                        dataset=self.train_data,
                        batch_size=batch_size,
                        window_size=model_hyper_params['window_size'],
                        window_step=model_hyper_params['window_step'],
                        shuffle=False,
                        padding_type='right',
                        sample_with_replace=False,
                        verbose=False,
                        mask_position='None',
                        n_masked_timesteps=0)
                    model.fit(dataloader)

                    img_name = f"CBLOF_{idx + 1}.png"
                    img_path = os.path.join(self.img_dir, img_name)
                    logger.info(f'img_path is {img_path} ')

                    test_dataloader = Loader(
                        dataset=self.test_data,
                        batch_size=self.batch_size,
                        window_size=model_hyper_params['window_size'],
                        window_step=model_hyper_params['window_step'],
                        shuffle=False,
                        padding_type='right',
                        sample_with_replace=False,
                        verbose=False,
                        mask_position='None',
                        n_masked_timesteps=0
                    )

                    for batch in test_dataloader:
                        Y, Y_hat, mask = model.forward(batch)

                        Y, Y_hat, mask = Y.detach().cpu().numpy(), Y_hat.detach().cpu().numpy(), mask.detach().cpu().numpy()

                    batch_num = 0
                    feature_num = 0
                    fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15, 4))
                    axes.plot(Y[batch_num, feature_num, :].flatten(), c='darkblue', label='Y')
                    axes.plot(Y_hat[batch_num, feature_num, :].flatten(), c='red', label='Y_hat')
                    axes.legend(fontsize=16)
                    plt.savefig(img_path, format='png')
                    plt.clf()
                    plt.close()

                    # Save the model
                    self.logging_obj.save(obj=model,
                                          obj_name=f"CBLOF_{idx + 1}",
                                          obj_meta={
                                              'train_hyperparameters':
                                                  train_hyper_params,
                                              'model_hyperparameters':
                                                  model_hyper_params
                                          },
                                          obj_class=self.logging_hierarchy)
                except Exception:
                    logger.exception(f"CBLOF_{idx + 1} failed to train -- skipping, continuing")
    def train_rnn(self):
        # RNN's ablation axis (max_steps) is in the training grid, so name the
        # instances by enumerating (train, model) pairs: base pairs first (RNN_1..3),
        # then RNN_ABLATION_PAIRS.
        base_pairs = [
            (train_hp, model_hp)
            for train_hp in ParameterGrid(RNN_TRAIN_PARAM_GRID)
            for model_hp in ParameterGrid(RNN_PARAM_GRID)
        ]
        all_pairs = self._configs(base_pairs + list(RNN_ABLATION_PAIRS))
        for idx, (train_hyper_params, model_hyper_params) in enumerate(tqdm(all_pairs)):
            training_args = TrainingArguments(**train_hyper_params)
            model = RNN(**model_hyper_params)

            if not self.overwrite:
                if self.logging_obj.check_file_exists(
                        obj_class=self.logging_hierarchy,
                        obj_name=f"RNN_{idx+1}"):
                    print(f'Model RNN_{idx+1} already trained!')
                    continue

            trainer = Trainer(model=model,
                              args=training_args,
                              train_dataset=self.train_data,
                              eval_dataset=None,
                              verbose=self.verbose)
            trainer.train()

            # eval the model
            test_dataloader = Loader(
                dataset=self.test_data,
                batch_size=self.batch_size,
                window_size=model_hyper_params['window_size'],
                window_step=model_hyper_params['window_step'],
                shuffle=False,
                padding_type='right',
                sample_with_replace=False,
                verbose=False,
                mask_position='None',
                n_masked_timesteps=0
            )

            img_name = f"RNN_{idx+1}.png"
            img_path = os.path.join(self.img_dir, img_name)
            logger.info(f'img_path is {img_path} ')

            # We'll just visualize the prediction in the first batch
            for batch in test_dataloader:
                batch_size, n_features, window_size = batch['Y'].shape
                Y, Y_hat, mask = trainer.model.forward(batch)

                Y, Y_hat, mask = Y.detach().cpu().numpy(), Y_hat.detach().cpu().numpy(), mask.detach().cpu().numpy()
                Y = Y.reshape(n_features, -1)[:, :window_size]  # to [n_features, n_time]
                Y_hat = Y_hat.reshape(n_features, -1)[:, :window_size]  # to [n_features, n_time]
                mask = mask.reshape(n_features, -1)[:, :window_size]  # to [n_features, n_time]

                break

            feature_num = 0
            fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15, 4))
            axes.plot(Y[feature_num, :512], c='darkblue', label='Y')
            axes.plot(Y_hat[feature_num, :512], c='red', label='Y_hat')
            axes.legend(fontsize=16)

            plt.savefig(img_path, format='png')
            plt.clf()
            plt.close()



            # Save the model
            self.logging_obj.save(obj=trainer.model,
                                  obj_name=f"RNN_{idx+1}",
                                  obj_meta={
                                      'train_hyperparameters':
                                      train_hyper_params,
                                      'model_hyperparameters':
                                      model_hyper_params
                                  },
                                  obj_class=self.logging_hierarchy)

    def train_rm(self):
        MODEL_ID = 0
        model_hyper_param_configurations = self._configs(ParameterGrid(RM_PARAM_GRID))
        train_hyper_param_configurations = list(
            ParameterGrid(RM_TRAIN_PARAM_GRID))
        for train_hyper_params in tqdm(train_hyper_param_configurations):
            for model_hyper_params in tqdm(model_hyper_param_configurations):
                model = RunningMean(**model_hyper_params)

                if not self.overwrite:
                    if self.logging_obj.check_file_exists(
                            obj_class=self.logging_hierarchy,
                            obj_name=f"RM_{MODEL_ID+1}"):
                        print(f'Model RM_{MODEL_ID+1} already trained!')
                        continue

                MODEL_ID = MODEL_ID + 1

                # eval the model
                test_dataloader = Loader(
                    dataset=self.test_data,
                    batch_size=self.batch_size,
                    window_size=model_hyper_params['window_size'],
                    window_step=model_hyper_params['window_step'],
                    shuffle=False,
                    padding_type='right',
                    sample_with_replace=False,
                    verbose=False,
                    mask_position='None',
                    n_masked_timesteps=0
                )

                img_name = f"RM_{MODEL_ID}.png"
                img_path = os.path.join(self.img_dir, img_name)
                logger.info(f'img_path is {img_path} ')


                # We'll just visualize the prediction in the first batch
                for batch in test_dataloader:
                    Y, Y_hat, mask = model.forward(batch)
                    break

                batch_num = 0
                feature_num = 0
                fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15, 4))
                axes.plot(Y[feature_num, :].flatten(), c='darkblue', label='Y')
                axes.plot(Y_hat[feature_num, :].flatten(), c='red', label='Y_hat')
                axes.legend(fontsize=16)
                plt.savefig(img_path, format='png')
                plt.clf()
                plt.close()

                # Save the model
                self.logging_obj.save(obj=model,
                                      obj_name=f"RM_{MODEL_ID}",
                                      obj_meta={
                                          'train_hyperparameters':
                                          train_hyper_params,
                                          'model_hyperparameters':
                                          model_hyper_params
                                      },
                                      obj_class=self.logging_hierarchy)

    def train_nn(self, batch_size=32):
        model_hyper_param_configurations = (
            list(ParameterGrid(NN_PARAM_GRID)) + list(ParameterGrid(NN_SMALLWIN_PARAM_GRID))
            + list(ParameterGrid(NN_ABLATION_PARAM_GRID)))
        model_hyper_param_configurations = self._configs(model_hyper_param_configurations)
        train_hyper_param_configurations = list(
            ParameterGrid(NN_TRAIN_PARAM_GRID))
        for train_hyper_params in tqdm(train_hyper_param_configurations):
            # idx, not a manually-incremented counter -- see train_lof's comment.
            for idx, model_hyper_params in enumerate(tqdm(model_hyper_param_configurations)):
                model = NearestNeighbors(**model_hyper_params)
                print(f"Model KNN_{idx+1} Params: {json.dumps(model_hyper_params)}")

                if not self.overwrite:
                    if self.logging_obj.check_file_exists(
                            obj_class=self.logging_hierarchy,
                            obj_name=f"KNN_{idx+1}"):
                        print(f'Model KNN_{idx+1} already trained!')

                        continue

                train_dataloader = Loader(
                    dataset=self.train_data,
                    batch_size=batch_size,
                    window_size=model_hyper_params['window_size'],
                    window_step=model_hyper_params['window_step'],
                    shuffle=False,
                    padding_type='right',
                    sample_with_replace=False,
                    verbose=False,
                    mask_position='None',
                    n_masked_timesteps=0)
                model.fit(train_dataloader)

                # eval the model

                # Must match the fitted window_size/window_step (kneighbors needs the same
                # input dimension).
                test_dataloader = Loader(dataset=self.test_data,
                                    batch_size=8,
                                    window_size=model_hyper_params['window_size'],
                                    window_step=model_hyper_params['window_step'],
                                    shuffle=False,
                                    padding_type='right',
                                    sample_with_replace=False,
                                    verbose=False,
                                    mask_position='None',
                                    n_masked_timesteps=0)

                img_name = f"KNN_{idx+1}.png"
                img_path = os.path.join(self.img_dir, img_name)
                logger.info(f'img_path is {img_path} ')

                # We'll just visualize the prediction in the first batch
                for batch in test_dataloader:
                    Y, Y_hat, mask = model.forward(batch)
                    break

                batch_num = 0  # Use first batch (safe for any batch size)
                feature_num = 0
                fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15, 4))
                axes.plot(Y[batch_num, feature_num, :].flatten(), c='darkblue', label='Y')
                axes.plot(Y_hat[batch_num, feature_num, :].flatten(), c='red', label='Y_hat')
                axes.legend(fontsize=16)
                plt.savefig(img_path, format='png')
                plt.clf()
                plt.close()





                # Save the model
                self.logging_obj.save(obj=model,
                                      obj_name=f"KNN_{idx+1}",
                                      obj_meta={
                                          'train_hyperparameters':
                                          train_hyper_params,
                                          'model_hyperparameters':
                                          model_hyper_params
                                      },
                                      obj_class=self.logging_hierarchy)

    def train_pyod(self,model_name:str,batch_size=32):
        # PYOD_SMALLWIN_PARAM_GRID is shared by every train_pyod architecture
        # (IFOREST/HBOS/AUTOENCODER), same as PYOD_PARAM_GRID.
        model_hyper_param_configurations = (
            list(ParameterGrid(PYOD_PARAM_GRID)) + list(ParameterGrid(PYOD_SMALLWIN_PARAM_GRID)))
        # The ablation grids are architecture-specific (e.g. IForest's
        # n_estimators), so only the matching one is appended.
        _pyod_ablation_grid_by_model = {
            'IFOREST': IFOREST_ABLATION_PARAM_GRID,
            'HBOS': HBOS_ABLATION_PARAM_GRID,
            'AUTOENCODER': AUTOENCODER_ABLATION_PARAM_GRID,
        }
        upper_model_name = model_name.upper()
        if upper_model_name in _pyod_ablation_grid_by_model:
            model_hyper_param_configurations += list(
                ParameterGrid(_pyod_ablation_grid_by_model[upper_model_name]))
        model_hyper_param_configurations = self._configs(model_hyper_param_configurations)
        train_hyper_param_configurations = list(
            ParameterGrid(PYOD_TRAIN_PARAM_GRID))
        for train_hyper_params in tqdm(train_hyper_param_configurations):
            # idx, not a manually-incremented counter -- see train_lof's comment.
            for idx, model_hyper_params in enumerate(tqdm(model_hyper_param_configurations)):
                model = PyodModel(model_name,**model_hyper_params)

                if not self.overwrite:
                    if self.logging_obj.check_file_exists(
                            obj_class=self.logging_hierarchy,
                            obj_name=f"{upper_model_name}_{idx + 1}"):
                        print(f'Model {upper_model_name}_{idx + 1} already trained!')
                        continue

                dataloader = Loader(
                    dataset=self.train_data,
                    batch_size=batch_size,
                    window_size=model_hyper_params['window_size'],
                    window_step=model_hyper_params['window_step'],
                    shuffle=False,
                    padding_type='right',
                    sample_with_replace=False,
                    verbose=False,
                    mask_position='None',
                    n_masked_timesteps=0)
                model.fit(dataloader)

                img_name = f"{upper_model_name}_{idx + 1}.png"
                img_path = os.path.join(self.img_dir, img_name)
                logger.info(f'img_path is {img_path} ')

                test_dataloader = Loader(
                    dataset=self.test_data,
                    batch_size=self.batch_size,
                    window_size=model_hyper_params['window_size'],
                    window_step=model_hyper_params['window_step'],
                    shuffle=False,
                    padding_type='right',
                    sample_with_replace=False,
                    verbose=False,
                    mask_position='None',
                    n_masked_timesteps=0
                )

                for batch in test_dataloader:
                    Y, Y_hat, mask = model.forward(batch)

                    Y, Y_hat, mask = Y.detach().cpu().numpy(), Y_hat.detach().cpu().numpy(), mask.detach().cpu().numpy()

                batch_num = 0
                feature_num = 0
                fig, axes = plt.subplots(1, 1, sharey=True, figsize=(15, 4))
                axes.plot(Y[batch_num, feature_num, :].flatten(), c='darkblue', label='Y')
                axes.plot(Y_hat[batch_num, feature_num, :].flatten(), c='red', label='Y_hat')
                axes.legend(fontsize=16)
                plt.savefig(img_path, format='png')
                plt.clf()
                plt.close()

                # Save the model
                self.logging_obj.save(obj=model,
                                      obj_name=f"{upper_model_name}_{idx + 1}",
                                      obj_meta={
                                          'train_hyperparameters':
                                              train_hyper_params,
                                          'model_hyperparameters':
                                              model_hyper_params
                                      },
                                      obj_class=self.logging_hierarchy)

