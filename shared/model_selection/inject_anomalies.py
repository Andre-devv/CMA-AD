#!/usr/bin/env python
# -*- coding: utf-8 -*-

# Copyright Amazon.com, Inc. or its affiliates. All Rights Reserved.
# SPDX-License-Identifier: Apache-2.0

import numpy as np
from scipy import interpolate
from scipy.signal import fftconvolve, find_peaks
from scipy.stats import bernoulli, norm
from sklearn.model_selection import ParameterGrid
from sklearn.neighbors import NearestNeighbors

from shared.model_selection.anomaly_parameters import ANOMALY_PARAM_GRID


def _constant_timseries(T):
    return np.all(T == T[0])


def moving_average(x, w):
    return np.convolve(x, np.ones(w), 'same') / w


def Inject(data, anomaly_types):
    random_state = np.random.randint(1, 10000)

    anomaly_obj = InjectAnomalies(random_state=random_state,
                                  verbose=False,
                                  max_window_size=128,
                                  min_window_size=8)
    T = data.entities[0].Y
    data_std = max(np.std(T), 0.01)
    T_a_concatenated = []
    anomaly_sizes_concatenated = []
    anomaly_labels_concatenated = []

    for anomaly in anomaly_types:
        for anomaly_params in list(
                ParameterGrid(ANOMALY_PARAM_GRID[anomaly])):
            anomaly_params['T'] = T
            anomaly_params['scale'] = anomaly_params['scale'] * data_std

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
    data.entities[0].labels = anomaly_labels_concatenated
    data.total_time = T_a_concatenated.shape[1]
    return data, anomaly_sizes


def InjectHybrid(data, anomaly_types, num_synthetic=5, window_size=None, seed=None):
    """
    Inject synthetic anomalies while PRESERVING real anomalies.
    Adds synthetic anomalies to specific locations in the original data.

    Parameters
    ----------
    data : Dataset
        Original data with potential real anomalies
    anomaly_types : list
        Types of anomalies to inject (e.g., ['spikes', 'contextual']). Cycled
        round-robin across the ``num_synthetic`` windows (window ``i`` gets
        ``anomaly_types[i % len(anomaly_types)]``) rather than sampled
        randomly, so every requested type is guaranteed to appear at least
        once whenever ``num_synthetic >= len(anomaly_types)``.
    num_synthetic : int
        Number of synthetic anomaly instances to add
    window_size : int, optional
        Fixed length for every injected window. ``None`` (default) keeps the
        original per-window random size in ``[8, min(33, len(normal)//2))``.
    seed : int, optional
        Deterministic seed. ``None`` (default) keeps the original behaviour
        of drawing a random_state from whatever the caller's global numpy
        RNG state currently is.

    Returns
    -------
    data : Dataset
        Data with both real and synthetic anomalies
    anomaly_info : dict
        Information about injected anomalies
    """
    random_state = seed if seed is not None else np.random.randint(1, 10000)
    np.random.seed(random_state)

    anomaly_obj = InjectAnomalies(random_state=random_state,
                                  verbose=False,
                                  max_window_size=32,  # Smaller windows
                                  min_window_size=8)
    
    # Get original data
    T_original = data.entities[0].Y.copy()  # Shape: (n_features, n_timestamps)
    n_features, n_timestamps = T_original.shape
    data_std = max(np.std(T_original), 0.01)
    
    # Keep the original labels. They are stored as (1, n_timestamps) and
    # flattened to 1D here, since the indexing below works on a 1D time axis;
    # the shape is restored before writing them back.
    original_labels_shape = None
    if hasattr(data.entities[0], 'labels') and data.entities[0].labels is not None:
        labels = data.entities[0].labels.copy()
        original_labels_shape = labels.shape
        if labels.ndim > 1:
            labels = labels.ravel()
        real_anomaly_count = int(np.sum(labels))
        has_real_anomalies = real_anomaly_count > 0
    else:
        labels = np.zeros(n_timestamps)
        real_anomaly_count = 0
        has_real_anomalies = False
    
    # Get non-anomalous indices where we can inject synthetic anomalies
    normal_indices = np.where(labels == 0)[0]

    min_normal_region = max(20, window_size or 0)
    if len(normal_indices) < min_normal_region:
        # Not enough normal regions, return original
        anomaly_info = {
            'real_anomalies': real_anomaly_count,
            'synthetic_added': 0,
            'total_anomalies': real_anomaly_count,
            'success_rate': 0.0
        }
        return data, anomaly_info

    synthetic_added = 0
    T_modified = T_original.copy()

    # Inject synthetic anomalies at random normal locations
    for i in range(num_synthetic):
        if len(normal_indices) < min_normal_region:
            break

        # Choose a random normal location
        idx = np.random.choice(normal_indices)

        # Anomaly window size. With a caller-supplied window_size (period), the width
        # still varies per window (0.5x-1.5x), so that the training anomalies are not all
        # of one duration (cf. Carmona et al. 2021, NCAD).
        if window_size is not None:
            lo = max(2, int(round(window_size * 0.5)))
            hi = max(lo + 1, int(round(window_size * 1.5)))
            ws = max(2, min(np.random.randint(lo, hi + 1), n_timestamps // 4 or 2))
        else:
            ws = np.random.randint(8, min(33, len(normal_indices) // 2))
        start_idx = max(0, idx - ws // 2)
        end_idx = min(n_timestamps, start_idx + ws)

        # Skip if this would overlap with real anomalies
        if np.any(labels[start_idx:end_idx] == 1):
            continue

        # Choose random feature to inject anomaly
        feature_id = np.random.randint(0, n_features)

        # Anomaly type round-robin across windows, so every requested type appears.
        anomaly_type = anomaly_types[i % len(anomaly_types)]

        # Linear ramp-in/ramp-out envelope (cf. Carmona et al. 2021, Sec. 4.7):
        # strength 0 at the window edges, full at the centre, instead of a hard step.
        # Additive types scale by the envelope; 'scale' blends its factor towards 1.0.
        w_len = end_idx - start_idx
        ramp_len = max(1, int(round(w_len * 0.25)))
        if w_len > 2 * ramp_len:
            env = np.ones(w_len)
            env[:ramp_len] = np.linspace(0.0, 1.0, ramp_len)
            env[-ramp_len:] = np.linspace(1.0, 0.0, ramp_len)
        else:
            half = np.linspace(0.0, 1.0, (w_len + 1) // 2)
            env = np.concatenate([half, half[::-1]])[:w_len]

        # Inject synthetic anomaly at this specific location
        try:
            if anomaly_type == 'spikes':
                # Add spike anomaly
                spike_magnitude = data_std * np.random.uniform(2, 5)
                spike_direction = np.random.choice([-1, 1])
                T_modified[feature_id, start_idx:end_idx] += spike_direction * spike_magnitude * env
                labels[start_idx:end_idx] = 1
                synthetic_added += 1

            elif anomaly_type == 'contextual':
                # Contextual drift is already a gradual ramp, so no envelope here.
                drift = np.linspace(0, data_std * np.random.uniform(1.0, 4), end_idx - start_idx)
                T_modified[feature_id, start_idx:end_idx] += drift
                labels[start_idx:end_idx] = 1
                synthetic_added += 1

            elif anomaly_type == 'scale':
                # Rescale the window's amplitude (Goswami et al. ICLR 2023, App. A.5), with
                # a continuous factor; the envelope blends it towards 1.0 at the edges.
                log_scale = np.random.uniform(np.log(0.15), np.log(6.0))
                amplitude_scaling = float(np.exp(log_scale))
                effective_scale = 1.0 + env * (amplitude_scaling - 1.0)
                T_modified[feature_id, start_idx:end_idx] *= effective_scale
                labels[start_idx:end_idx] = 1
                synthetic_added += 1

            elif anomaly_type == 'noise':
                # Add Gaussian noise to the window (OE 'Synthetic (Noise)')
                noise_std = data_std * np.random.uniform(0.5, 2.0)
                T_modified[feature_id, start_idx:end_idx] += np.random.normal(
                    0, noise_std, size=(end_idx - start_idx)) * env
                labels[start_idx:end_idx] = 1
                synthetic_added += 1

            # Remove these indices from normal_indices
            normal_indices = np.setdiff1d(normal_indices, np.arange(start_idx, end_idx))

        except Exception:
            continue  # Skip on error
    
    # Update the data entity
    data.entities[0].Y = T_modified
    data.entities[0].labels = (
        labels.reshape(original_labels_shape) if original_labels_shape is not None else labels
    )
    
    anomaly_info = {
        'real_anomalies': real_anomaly_count,
        'synthetic_added': synthetic_added,
        'total_anomalies': int(np.sum(labels)),
        'success_rate': synthetic_added / num_synthetic if num_synthetic > 0 else 0
    }
    
    return data, anomaly_info


class InjectAnomalies:

    def __init__(self,
                 random_state: int = 0,
                 verbose: bool = False,
                 max_window_size: int = 128,
                 min_window_size: int = 8):
        """
        
        Parameters
        ----------
        random_state: int
            Random state
        
        verbose: bool
            Controls verbosity

        max_window_size: int
            Maximum window size of the anomaly

        min_window_size: int
            Minimum window size of the anomaly
        """
        self.random_state = random_state
        np.random.seed(seed=self.random_state)
        self._VALID_ANOMALY_TYPES = [
            'spikes', 'contextual', 'flip', 'speedup', 'noise', 'cutoff',
            'scale', 'wander', 'average'
        ]
        self.verbose = verbose
        self.max_window_size = max_window_size
        self.min_window_size = min_window_size
        assert max_window_size > min_window_size, "Maximum window size must be greater than the minimum window size."

    def __str__(self):
        InjectAnomaliesObject = {
            'random_state': self.random_state,
            'anomaly_types': self._VALID_ANOMALY_TYPES,
            'verbosity': self.verbose,
            'max_window_size': self.max_window_size,
            'min_window_size': self.min_window_size,
        }
        return f'InjectAnomaliesObject: {InjectAnomaliesObject}'

    def compute_crosscorrelation(self, T):
        return np.corrcoef(T)

    def compute_window_size(self, T):
        T = (T - T.mean()).squeeze()
        autocorr = fftconvolve(T, T, mode='same')
        self.peaks, _ = find_peaks(autocorr, distance=self.min_window_size)
        
        # Handle empty peaks array (no peaks detected)
        if len(self.peaks) > 1:
            peak_diff_mean = int(np.diff(self.peaks).mean())
        else:
            # Fallback to min_window_size if no peaks or only 1 peak
            peak_diff_mean = self.min_window_size
        
        window_size = min(
            max(peak_diff_mean, self.min_window_size),
            self.max_window_size)
        if self.verbose:
            print(f'Window size: {window_size}')
        return window_size

    def inject_spikes(self, n: int, p: float = 0.2, scale: float = 0.8):
        # In scipy the parameter b works as the alpha, and scale as the xm, of the classic definition.
        mask = bernoulli.rvs(p=p, size=n)
        spikes = norm.rvs(loc=0, scale=scale, size=n)
        return mask * spikes

    def inject_contextual_anomaly(self,
                                  window: np.ndarray,
                                  scale: float = 0.8):
        """To inject an anomaly, compose a linear transformation (AX + b) with the time signal
        """
        a = norm.rvs(loc=1, scale=scale)
        b = norm.rvs(loc=0, scale=scale)
        return a * window + b - window

    def compute_anomaly_properties(self, T):
        if T.ndim > 1:
            _, n_time = T.shape
        else:
            n_time = T.shape

        self.estimated_window_size = self.compute_window_size(
            T[self.anomalous_feature, :])
        self.anomaly_length = np.random.randint(
            1, self.max_anomaly_length)  # Length of anomaly

        self.anomaly_start = -1
        self.anomaly_end = n_time + 1

        # Find a suitable anomaly start and end time
        n_peaks = len(self.peaks)
        
        # Handle case where there are too few peaks
        if n_peaks == 0:
            # No peaks detected - use random position in middle 80% of data
            self.anomaly_start = int(0.1 * n_time)
            self.anomaly_end = min(
                self.anomaly_start + self.anomaly_length * self.estimated_window_size, 
                n_time
            )
        else:
            # Calculate safe range for peak selection
            min_peak_idx = int(np.ceil(0.1 * n_peaks))
            if min_peak_idx >= n_peaks:
                min_peak_idx = 0  # Use first peak if 10% threshold is too high
            
            first_peak_idx = self.peaks[np.random.randint(min_peak_idx, n_peaks)]
            self.anomaly_start = max(
                first_peak_idx - self.estimated_window_size // 2, 0)
            self.anomaly_end = min(
                self.anomaly_start + self.anomaly_length * self.estimated_window_size, 
                n_time
            )

        if self.verbose:
            print(
                f'Anomaly start: {self.anomaly_start} end: {self.anomaly_end}')

    def get_valid_anomaly_types(self):
        return self._VALID_ANOMALY_TYPES

    def get_default_anomaly_parameters(self):
        return self

    def set_random_anomaly_parameters(self):
        self.amplitude_scaling = np.random.choice([0.25, 0.3, 0.5, 2, 3, 4],
                                                  size=1).squeeze()
        self.speed = np.random.choice([0.25, 0.3, 0.5, 2, 3, 4],
                                      size=1).squeeze()
        self.constant_type = np.random.choice(
            ['quantile', 'noisy_0', 'noisy_1', '0', '1'], size=1).squeeze()
        self.baseline = np.random.choice([-0.3, -0.2, -0.1, 0.1, 0.2, 0.3],
                                         size=1).squeeze()

    def inject_anomalies(self,
                         T: np.ndarray,
                         anomaly_type='contextual',
                         random_parameters: bool = False,
                         max_anomaly_length: int = 4,
                         anomaly_size_type: float = 'mae',
                         feature_id: int = None,
                         correlation_scaling: int = 5,
                         anomaly_propensity: float = 0.5,
                         scale: float = 2,
                         speed: float = 2,
                         noise_std: float = 0.05,
                         amplitude_scaling: float = 2,
                         constant_type: str = 'noisy_0',
                         constant_quantile: float = 0.75,
                         baseline: float = 0.2,
                         ma_window: int = 2):
        """Function to inject different kinds of anomalies.
        
        Parameters
        ----------
        T: np.ndarray
            Timeseries
        
        anomaly_type: str
            Type of anomaly to inject. Can be one of spikes, contextual, flip, speedup, noise, 
            cutoff, scale and wander. 

        random_paramters: bool
            Whether to randomly initialize anomaly injection parameters
        
        feature_id: int
            The feature index to inject the anomaly at.

        max_anomaly_length: int
            Maximum length of anomaly in terms of windows. By default, 4.

        anomaly_size_type: float
            Metric to measure the size of an injected anomaly. Can be one of `mae`, 
            `nearest` and `mse`. By default, it is set to `mae`.

        correlation_scaling: int
            Parameter to scale the correlation between variables of a multi-variate timeseries. 
        
        anomaly_propensity: float
            Probability that we insert a spike anomaly at time t. 

        scale: float
            Standard deviation of the normal distribution which governs the 
            slope and intercept parameters of contextual and spike anomaly injection. 
        
        speed: float
            Parameter for `speed` anomaly injection. Slow down or fasten a window
            of timeseries. By default, increases frequency by a factor of 2. 
        
        noise_std: float
            Parameter for `noise` anomaly injection. Standard deviation of gaussian
            noise. By default, 0.05. 
        
        amplitude_scaling:float=2
            Parameter for `scale` anomaly injection. Scale the amplitude of a window 
            of timeseries. By default, scale the amplitude by a factor of 2.
        
        constant_type: str
            Parameter for `cutoff` anomaly injection. Replace a window of timeseries 
            to a constant value. Possible options include setting the window to the 
            a specific `quantile`, `0`, `1`, `noisy_0` and `noisy_1`.
        
        constant_quantile: float
            Parameter for `cutoff` anomaly injection. Quantile of the value to cutoff
            the values of the window. It is only considered when the constant type is
            `quantile`. By default, set to 0.75.

        baseline: float
            Parameter for `wander` anomaly injection. Induces a baseline wander. The 
            exent of the positive or negative elevation gain is specified by the 
            baseline parameter. By default, it is set to 0.2.
        """
        if random_parameters:
            self.set_random_anomaly_parameters()

        self.max_anomaly_length = max_anomaly_length
        self.speed = speed
        self.noise_std = noise_std
        self.constant_type = constant_type
        self.amplitude_scaling = amplitude_scaling
        self.constant_quantile = constant_quantile
        self.baseline = baseline
        self.ma_window = ma_window

        if anomaly_type not in self._VALID_ANOMALY_TYPES:
            raise ValueError(
                f'anomaly_type must be in {self._VALID_ANOMALY_TYPES} but {anomaly_type} was passed.'
            )
        if T.ndim > 1:
            n_features, _ = T.shape
        else:
            n_features = T.shape

        timeseries_with_anomalies = T.copy()

        # Choose a feature at random (which is at the heart of the anomaly)
        if feature_id is None:
            if T.ndim > 1:
                features_with_signal = np.where(np.std(T, axis=1) > 0)[0]
            else:
                features_with_signal = np.where(np.std(T) > 0)[0]
            self.anomalous_feature = np.random.choice(features_with_signal)
        else:
            self.anomalous_feature = feature_id

        if self.verbose:
            print(f'Feature {self.anomalous_feature} has an anomaly!')

        # Compute the correlation of this feature with all other features
        if len(T) > 1:
            if T.ndim > 1:
                correlation_vec = self.compute_crosscorrelation(T)[
                    self.anomalous_feature]
                correlation_vec = np.sign(correlation_vec) * np.power(
                    np.abs(correlation_vec), 1 / correlation_scaling)
                correlation_vec[np.isnan(correlation_vec)] = 0
        else:
            correlation_vec = np.ones(1)
        if self.verbose:
            print(f'Correlation scaling vector: {correlation_vec}')

        # Compute properties of the injected anomaly
        self.compute_anomaly_properties(T)
        if self.verbose:
            print(
                f'Length of anomaly for flip, speedup, noise, cutoff, scale and wander anomalies: {self.anomaly_length}'
            )

        if anomaly_type == 'spikes':
            spikes = self.inject_spikes(n=T.shape[1],
                                        p=anomaly_propensity,
                                        scale=scale)
            timeseries_with_anomalies = timeseries_with_anomalies + np.tile(
                spikes, (len(T), 1)) * correlation_vec[:, None]
            spike_labels = (np.abs(spikes) > 0.05).astype(int)

        elif anomaly_type == 'contextual':
            anomaly = self.inject_contextual_anomaly(
                T[:, self.anomaly_start:self.anomaly_end], scale=scale)
            timeseries_with_anomalies[:, self.anomaly_start:self.
            anomaly_end] = anomaly * correlation_vec[:,
                                     None] + T[:,
                                             self
                                             .
                                             anomaly_start:
                                             self
                                             .
                                             anomaly_end]

        elif anomaly_type == 'flip':
            for i in range(n_features):
                timeseries_with_anomalies[i, self.anomaly_start:self.anomaly_end] = \
                    timeseries_with_anomalies[i, self.anomaly_start:self.anomaly_end][::-1]

        elif anomaly_type == 'speedup':
            if self.verbose: print(f'Speed: {self.speed}')
            xnew = np.linspace(
                0, self.anomaly_end - self.anomaly_start - 1,
                int((self.anomaly_end - self.anomaly_start) / self.speed))
            ynew = np.zeros((n_features, len(xnew)))

            for i in range(n_features):  # Interpolate for each feature
                interpf = interpolate.interp1d(
                    np.arange(self.anomaly_end - self.anomaly_start),
                    timeseries_with_anomalies[
                    i, self.anomaly_start:self.anomaly_end])
                ynew[i, :] = interpf(xnew)

            timeseries_with_anomalies = np.concatenate([
                timeseries_with_anomalies[:, :self.anomaly_start], ynew,
                timeseries_with_anomalies[:, self.anomaly_end:]
            ],
                axis=1)
            # Define anomaly scores in an absolute fashion instead
            anomaly_size = np.zeros(timeseries_with_anomalies.shape[1])
            anomaly_size[self.anomaly_start:self.anomaly_start +
                                            ynew.shape[1]] = 1

        elif anomaly_type == 'noise':
            timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] = \
                timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] \
                + np.random.normal(size=(self.anomaly_end - self.anomaly_start), scale=self.noise_std)

        elif anomaly_type == 'cutoff':
            if self.verbose: print(f'Constant: {self.constant_type}')
            if self.constant_type == 'quantile':
                timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] = \
                    np.quantile(timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end],
                                self.constant_quantile)
            elif self.constant_type == '0':
                timeseries_with_anomalies[:, self.anomaly_start:self.
                anomaly_end] = 0
            elif self.constant_type == '1':
                timeseries_with_anomalies[:, self.anomaly_start:self.
                anomaly_end] = 1
            elif self.constant_type == 'noisy_0':
                timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] = \
                    np.random.normal(size=(self.anomaly_end - self.anomaly_start), scale=0.01)
            elif self.constant_type == 'noisy_1':
                timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] = \
                    1 + np.random.normal(size=(self.anomaly_end - self.anomaly_start), scale=0.01)

        elif anomaly_type == 'scale':
            if self.verbose: print(f'Scale: {self.amplitude_scaling}')
            timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] = \
                self.amplitude_scaling * timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end]
            # NOTE: We can add correlation scaling here as well.

        elif anomaly_type == 'wander':
            if self.verbose: print(f'Baseline: {self.baseline}')
            timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end] = \
                np.linspace(0, self.baseline, self.anomaly_end - self.anomaly_start) + \
                timeseries_with_anomalies[:, self.anomaly_start:self.anomaly_end]
            timeseries_with_anomalies[:, self.anomaly_end:] = \
                timeseries_with_anomalies[:, self.anomaly_end:] + self.baseline

        elif anomaly_type == 'average':
            if self.verbose: print(f'Moving average window: {self.ma_window}')
            for i in range(n_features):  # Interpolate for each feature
                timeseries_with_anomalies[i, self.anomaly_start:self.anomaly_end] = \
                    moving_average(timeseries_with_anomalies[i, self.anomaly_start:self.anomaly_end], self.ma_window)

        # Compute anomaly sizes
        if anomaly_size_type == 'mae' and anomaly_type != 'speedup':
            anomaly_size = np.mean(np.abs(T - timeseries_with_anomalies),
                                   axis=0)
        elif anomaly_size_type == 'mse' and anomaly_type != 'speedup':
            anomaly_size = np.mean((T - timeseries_with_anomalies) ** 2, axis=0)
        elif anomaly_size_type == 'nearest' and anomaly_type != 'speedup':
            nearest = NearestNeighbors(n_neighbors=2,
                                       algorithm='ball_tree',
                                       metric='cityblock')
            nearest.fit(X=T.T)
            distances, _ = nearest.kneighbors(timeseries_with_anomalies.T)
            anomaly_size = distances.mean(axis=1) / len(T)

        # Compute anomaly labels
        anomaly_start = max(0, self.anomaly_start - self.min_window_size)
        if anomaly_type == 'speedup':
            anomaly_end = min(
                timeseries_with_anomalies.shape[1],
                self.anomaly_start + ynew.shape[1] + self.min_window_size)
        else:
            anomaly_end = min(timeseries_with_anomalies.shape[1],
                              self.anomaly_end + self.min_window_size)

        anomaly_labels = np.zeros(timeseries_with_anomalies.shape[1])
        anomaly_labels[anomaly_start:anomaly_end] = 1

        if anomaly_type == 'spikes':
            anomaly_labels = spike_labels

        return timeseries_with_anomalies, anomaly_size, anomaly_labels
