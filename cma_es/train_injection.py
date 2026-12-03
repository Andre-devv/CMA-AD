"""Train-split synthetic anomaly injection for CMA-ES/GA-Ens/naive-baseline
ensemble fitting on train splits with no real anomalies (SKAB/SMD/UCR train
folds are anomaly-free by construction).

Default mode 'spike': NCAD/CARLA-style point-outlier injection. Also
available: 'random' (label-only flip), 'coe' (NCAD's Contextual Outlier
Exposure), 'hybrid', 'level_shift', 'correlated_shift'/'correlated_shift_hf',
the Goswami et al. 2023 top-5 ('scale'/'noise'/'cutoff'/'contextual'/'speedup'),
and their pairwise 'mix_*' combinations.
"""
from copy import deepcopy

import numpy as np

# mode='spike' point-outlier type(s) to cycle through. Both enabled by
# default (CARLA's two-type minimum).
SPIKE_TYPES = ('point', 'contextual')

# mode='coe' window length is Uniform[COE_WINDOW_MIN, COE_WINDOW_MAX];
# donor must start >= COE_MIN_SEPARATION samples from the receiver.
COE_WINDOW_MIN = 10
COE_WINDOW_MAX = 50
COE_MIN_SEPARATION = 50

# Flat base rate shared by mode='random'/'spike'/'coe' -- matches
# Ensemble_GA.inject_synthetic_anomalies's historical fixed 10%.
RANDOM_FLIP_BASE_RATE = 0.10

# mode='spike' magnitude = Uniform(SPIKE_MAG_LOW, SPIKE_MAG_HIGH) * robust_sigma.
SPIKE_MAG_LOW = 2.0
SPIKE_MAG_HIGH = 4.0
SPIKE_BURST_MAX = 3              # single point or short burst -> 1-3 contiguous points
SPIKE_CONTEXT_WINDOW = 100       # 'contextual' events: +/- this many samples defines "local"

# inject_train_proxy_anomaly_copies' own rate multipliers (on top of the
# caller's rate_multiplier), calibrated against buffer-coverage saturation.
COPY_SPIKE_RATE_MULTIPLIER = 0.03
COPY_COE_RATE_MULTIPLIER = 1.0

# mode='correlated_shift_hf' calibration.
CS_HF_MAG_LOW = 1.0
CS_HF_MAG_HIGH = 1.0
COPY_CS_HF_RATE_MULTIPLIER = 3.0


def _random_point_flip(train_data, rate, seed):
    """Flip ``rate`` fraction of train labels to the missing class, uniformly
    at random over timesteps."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    labels = entity.labels
    original_shape = labels.shape
    flat = np.asarray(labels, dtype=np.float64).ravel().copy()
    n = flat.size
    present = np.unique(flat)
    current_class = present[0] if len(present) > 0 else 0
    missing_class = 1 - int(current_class)
    num_flipped = max(1, int(round(rate * n)))
    indices = rng.choice(n, num_flipped, replace=False)
    flat[indices] = missing_class
    entity.labels = flat.reshape(original_shape)
    entity.Y = np.array(entity.Y, dtype=np.float64, copy=True)
    return train_data, num_flipped


def _robust_sigma(x):
    """IQR-based scale estimate (IQR / 1.349), falling back to np.std (or 1.0)
    when the IQR is degenerate."""
    x = np.asarray(x, dtype=np.float64)
    q75, q25 = np.percentile(x, [75, 25])
    iqr = q75 - q25
    if iqr > 0:
        return iqr / 1.349
    std = np.std(x)
    return std if std > 0 else 1.0


def _inject_point_outliers(train_data, rate, seed, spike_types=SPIKE_TYPES,
                           mag_low=SPIKE_MAG_LOW, mag_high=SPIKE_MAG_HIGH,
                           burst_max=SPIKE_BURST_MAX,
                           context_window=SPIKE_CONTEXT_WINDOW):
    """NCAD/CARLA-style point-outlier injection. Cycles spike_types
    round-robin, mutates Y and labels in place, returns (train_data,
    n_injected)."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)  # (n_features, n_time)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    global_sigma = np.array([_robust_sigma(Y[f]) for f in range(n_features)])

    target_points = max(1, int(round(rate * n)))
    injected = 0
    event_idx = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        burst_len = int(rng.randint(1, burst_max + 1))
        if burst_len >= n:
            burst_len = n
        start = int(rng.randint(0, max(1, n - burst_len + 1)))
        idx = np.arange(start, min(start + burst_len, n))
        if flat_labels[idx].any():
            continue
        feature_id = int(rng.randint(0, n_features))
        spike_type = spike_types[event_idx % len(spike_types)]
        if spike_type == 'contextual':
            lo = max(0, start - context_window)
            hi = min(n, start + burst_len + context_window)
            scale = _robust_sigma(Y[feature_id, lo:hi])
        elif spike_type == 'point':
            scale = global_sigma[feature_id]
        else:
            raise ValueError(f"spike_types entries must be 'point' or 'contextual', got {spike_type!r}")
        magnitude = float(rng.uniform(mag_low, mag_high)) * scale
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        Y[feature_id, idx] += sign * magnitude
        flat_labels[idx] = 1
        injected += len(idx)
        event_idx += 1

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_window_swap(train_data, rate, seed, window_min=COE_WINDOW_MIN,
                        window_max=COE_WINDOW_MAX,
                        min_separation=COE_MIN_SEPARATION):
    """NCAD's Contextual Outlier Exposure, adapted to a single series: swaps
    a receiver window with a donor window from elsewhere in the same series
    (>= min_separation away), labels the receiver anomalous."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)  # (n_features, n_time)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        receiver_start = int(rng.randint(0, max(1, n - win_len + 1)))
        receiver_idx = np.arange(receiver_start, receiver_start + win_len)
        if flat_labels[receiver_idx].any():
            continue
        donor_start = int(rng.randint(0, max(1, n - win_len + 1)))
        if abs(donor_start - receiver_start) < min_separation:
            continue
        donor_idx = np.arange(donor_start, donor_start + win_len)
        if flat_labels[donor_idx].any():
            continue

        Y[:, receiver_idx] = Y[:, donor_idx]
        flat_labels[receiver_idx] = 1
        injected += win_len

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_correlated_shift(train_data, rate, seed, mag_low=SPIKE_MAG_LOW,
                             mag_high=SPIKE_MAG_HIGH, window_min=COE_WINDOW_MIN,
                             window_max=COE_WINDOW_MAX, feature_frac=0.5):
    """Correlated multi-feature level-shift over a window. EXPERIMENTAL, not
    yet fully validated. Not used in the thesis."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)  # (n_features, n_time)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]
    n_perturb = max(1, min(n_features, int(round(n_features * feature_frac))))

    global_sigma = np.array([_robust_sigma(Y[f]) for f in range(n_features)])

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue

        feature_ids = rng.choice(n_features, size=n_perturb, replace=False)
        magnitude_scale = float(rng.uniform(mag_low, mag_high))
        sign = 1.0 if rng.uniform() < 0.5 else -1.0  # same direction across features -> correlated
        for f in feature_ids:
            Y[f, idx] += sign * magnitude_scale * global_sigma[f]
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_level_shift(train_data, rate, seed, mag_low=SPIKE_MAG_LOW,
                        mag_high=SPIKE_MAG_HIGH, window_min=COE_WINDOW_MIN,
                        window_max=COE_WINDOW_MAX):
    """Sustained additive level-shift over a window, confined to the window
    (unlike Goswami et al. 2023's 'wander', which offsets the rest of the
    series permanently)."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)  # (n_features, n_time)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    global_sigma = np.array([_robust_sigma(Y[f]) for f in range(n_features)])

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue

        feature_id = int(rng.randint(0, n_features))
        magnitude = float(rng.uniform(mag_low, mag_high)) * global_sigma[feature_id]
        sign = 1.0 if rng.uniform() < 0.5 else -1.0
        Y[feature_id, idx] += sign * magnitude  # same constant offset across the whole window
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_correlated_swap(train_data, rate, seed, window_min=COE_WINDOW_MIN,
                            window_max=COE_WINDOW_MAX,
                            min_separation=COE_MIN_SEPARATION, feature_frac=0.5):
    """Partial-feature window swap. EXPERIMENTAL, not yet validated.
    Swaps genuine donor values for feature_frac of the features at the receiver window, leaving the rest untouched."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)  # (n_features, n_time)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]
    n_swap = max(1, min(n_features, int(round(n_features * feature_frac))))

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        receiver_start = int(rng.randint(0, max(1, n - win_len + 1)))
        receiver_idx = np.arange(receiver_start, receiver_start + win_len)
        if flat_labels[receiver_idx].any():
            continue
        donor_start = int(rng.randint(0, max(1, n - win_len + 1)))
        if abs(donor_start - receiver_start) < min_separation:
            continue
        donor_idx = np.arange(donor_start, donor_start + win_len)
        if flat_labels[donor_idx].any():
            continue

        swap_features = rng.choice(n_features, size=n_swap, replace=False)
        Y[np.ix_(swap_features, receiver_idx)] = Y[np.ix_(swap_features, donor_idx)]
        flat_labels[receiver_idx] = 1
        injected += win_len

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


# Goswami et al. (ICLR 2023) top-5 injection types -- reimplemented
# single-feature-scoped (not the paper's own all-feature broadcast).
GOSWAMI_TOP5_WINDOW_MIN = COE_WINDOW_MIN
GOSWAMI_TOP5_WINDOW_MAX = COE_WINDOW_MAX


def _inject_cutoff(train_data, rate, seed, window_min=GOSWAMI_TOP5_WINDOW_MIN,
                   window_max=GOSWAMI_TOP5_WINDOW_MAX, noise_scale=0.01):
    """Goswami 'cutoff': flatten a window on one feature to its own local
    mean plus small noise (a sensor stuck/flatlined anomaly)."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue
        feature_id = int(rng.randint(0, n_features))
        local_mean = float(np.mean(Y[feature_id, idx]))
        noise_std = noise_scale * _robust_sigma(Y[feature_id, idx])
        Y[feature_id, idx] = local_mean + rng.normal(0.0, noise_std, size=len(idx))
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_speedup(train_data, rate, seed, window_min=GOSWAMI_TOP5_WINDOW_MIN,
                    window_max=GOSWAMI_TOP5_WINDOW_MAX, speed_low=0.4, speed_high=2.5):
    """Goswami 'speedup': local time-warp on one feature via an interpolation
    round-trip (resample to a different length, then back), so series length
    never changes."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        if win_len < 4:
            continue
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue
        feature_id = int(rng.randint(0, n_features))
        speed = float(rng.uniform(speed_low, speed_high))
        warped_len = max(2, int(round(win_len / speed)))
        window_vals = Y[feature_id, idx]
        x_orig = np.linspace(0, 1, win_len)
        x_warp = np.linspace(0, 1, warped_len)
        warped = np.interp(x_warp, x_orig, window_vals)
        restored = np.interp(x_orig, x_warp, warped)
        Y[feature_id, idx] = restored
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_scale(train_data, rate, seed, window_min=GOSWAMI_TOP5_WINDOW_MIN,
                  window_max=GOSWAMI_TOP5_WINDOW_MAX, scale_low=0.25, scale_high=4.0):
    """Goswami 'scale': rescale a window's amplitude on one feature by a
    log-uniform multiplicative factor (dampening and amplifying equally
    likely)."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue
        feature_id = int(rng.randint(0, n_features))
        log_scale = rng.uniform(np.log(scale_low), np.log(scale_high))
        factor = float(np.exp(log_scale))
        Y[feature_id, idx] = Y[feature_id, idx] * factor
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_noise(train_data, rate, seed, window_min=GOSWAMI_TOP5_WINDOW_MIN,
                  window_max=GOSWAMI_TOP5_WINDOW_MAX, mag_low=0.5, mag_high=2.0):
    """Goswami 'noise': add robust_sigma-relative Gaussian noise to a window
    on one feature."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue
        feature_id = int(rng.randint(0, n_features))
        noise_std = float(rng.uniform(mag_low, mag_high)) * _robust_sigma(Y[feature_id, idx])
        Y[feature_id, idx] = Y[feature_id, idx] + rng.normal(0.0, noise_std, size=len(idx))
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


def _inject_contextual(train_data, rate, seed, window_min=GOSWAMI_TOP5_WINDOW_MIN,
                       window_max=GOSWAMI_TOP5_WINDOW_MAX, scale_low=0.5, scale_high=2.0,
                       shift_scale=1.0):
    """Goswami 'contextual': affine transform (a*X + b) over a window on one
    feature -- a drawn log-uniformly, b relative to the window's robust_sigma."""
    rng = np.random.RandomState(seed)
    entity = train_data.entities[0]
    Y = np.array(entity.Y, dtype=np.float64, copy=True)
    original_label_shape = entity.labels.shape
    flat_labels = np.array(entity.labels, dtype=np.float64).ravel().copy()
    n = flat_labels.size
    n_features = Y.shape[0]

    target_points = max(1, int(round(rate * n)))
    injected = 0
    attempts = 0
    max_attempts = max(50, target_points * 20)
    while injected < target_points and attempts < max_attempts:
        attempts += 1
        win_len = int(rng.randint(window_min, window_max + 1))
        win_len = min(win_len, max(1, n // 2))
        start = int(rng.randint(0, max(1, n - win_len + 1)))
        idx = np.arange(start, min(start + win_len, n))
        if flat_labels[idx].any():
            continue
        feature_id = int(rng.randint(0, n_features))
        window_vals = Y[feature_id, idx]
        a = float(np.exp(rng.uniform(np.log(scale_low), np.log(scale_high))))
        b = float(rng.normal(0.0, shift_scale * _robust_sigma(window_vals)))
        Y[feature_id, idx] = a * window_vals + b
        flat_labels[idx] = 1
        injected += len(idx)

    entity.Y = Y
    entity.labels = flat_labels.reshape(original_label_shape)
    return train_data, injected


GOSWAMI_TOP5_MODES = ('scale', 'noise', 'cutoff', 'contextual', 'speedup')


# Cyclic adjacent pairs over GOSWAMI_TOP5_MODES (5 mixes, not all C(5,2)=10)
# -- balanced coverage, each type appears in exactly 2 pairs.
MIX_PAIRS = {
    'mix_scale_noise': ('scale', 'noise'),
    'mix_noise_cutoff': ('noise', 'cutoff'),
    'mix_cutoff_contextual': ('cutoff', 'contextual'),
    'mix_contextual_speedup': ('contextual', 'speedup'),
    'mix_speedup_scale': ('speedup', 'scale'),
}


def _inject_mix(train_data, rate, seed, type_a, type_b, mix_fraction=0.5,
                window_min=None, window_max=None):
    """Inject type_a on mix_fraction of rate, then type_b on the rest, on the
    same series (both from GOSWAMI_TOP5_MODES). Mirrors _inject_hybrid's
    split-rate, sequential, seed-offset pattern."""
    window_min = COE_WINDOW_MIN if window_min is None else window_min
    window_max = COE_WINDOW_MAX if window_max is None else window_max
    fn_a = {
        'scale': _inject_scale, 'noise': _inject_noise, 'cutoff': _inject_cutoff,
        'contextual': _inject_contextual, 'speedup': _inject_speedup,
    }[type_a]
    fn_b = {
        'scale': _inject_scale, 'noise': _inject_noise, 'cutoff': _inject_cutoff,
        'contextual': _inject_contextual, 'speedup': _inject_speedup,
    }[type_b]
    rate_a = rate * mix_fraction
    rate_b = rate * (1.0 - mix_fraction)
    train_data, n_a = fn_a(train_data, rate_a, seed, window_min=window_min, window_max=window_max)
    train_data, n_b = fn_b(train_data, rate_b, seed + 1, window_min=window_min, window_max=window_max)
    return train_data, n_a + n_b


def _inject_hybrid(train_data, rate, seed, spike_fraction=0.5,
                   spike_types=SPIKE_TYPES, mag_low=SPIKE_MAG_LOW, mag_high=SPIKE_MAG_HIGH,
                   burst_max=SPIKE_BURST_MAX, context_window=SPIKE_CONTEXT_WINDOW,
                   coe_window_min=COE_WINDOW_MIN, coe_window_max=COE_WINDOW_MAX,
                   coe_min_separation=COE_MIN_SEPARATION):
    """Mix of spike-style magnitude perturbation and coe-style window swap,
    so the proxy signal contains both a distributional break and a
    temporal-structure break. spike_fraction splits rate between the two
    (default 0.5)."""
    spike_rate = rate * spike_fraction
    coe_rate = rate * (1.0 - spike_fraction)
    train_data, n_spike = _inject_point_outliers(
        train_data, spike_rate, seed, spike_types=spike_types,
        mag_low=mag_low, mag_high=mag_high, burst_max=burst_max,
        context_window=context_window,
    )
    train_data, n_coe = _inject_window_swap(
        train_data, coe_rate, seed + 1, window_min=coe_window_min,
        window_max=coe_window_max, min_separation=coe_min_separation,
    )
    return train_data, n_spike + n_coe


def inject_train_proxy_anomalies(
    train_data,
    anomaly_rate_test,
    rate_multiplier=1.0,
    seed=42,
    mode='spike',
    spike_types=SPIKE_TYPES,
    spike_mag_low=SPIKE_MAG_LOW,
    spike_mag_high=SPIKE_MAG_HIGH,
    spike_burst_max=SPIKE_BURST_MAX,
    spike_context_window=SPIKE_CONTEXT_WINDOW,
    coe_window_min=COE_WINDOW_MIN,
    coe_window_max=COE_WINDOW_MAX,
    coe_min_separation=COE_MIN_SEPARATION,
    hybrid_spike_fraction=0.5,
    cs_mag_low=0.3,
    cs_mag_high=0.6,
    cs_feature_frac=1.0,
):
    """Inject a pseudo-labeled proxy training signal into train_data (mutated
    in place and returned).

    Parameters
    ----------
    train_data : Dataset -- the entity's real train split (assumed single-class).
    anomaly_rate_test : float -- entity's real test-split anomaly rate; currently
        unused by every mode (all use a flat rate), kept so callers needn't branch.
    rate_multiplier : float -- scales RANDOM_FLIP_BASE_RATE for all modes.
    seed : int -- deterministic seed.
    mode : {'spike', 'random', 'coe', 'hybrid', 'level_shift', 'correlated_shift',
        'scale', 'noise', 'cutoff', 'contextual', 'speedup'} or a key of MIX_PAIRS.
        Default 'spike'.
    spike_types, spike_mag_low, spike_mag_high, spike_burst_max, spike_context_window :
        mode='spike' only -- see SPIKE_TYPES/SPIKE_MAG_LOW/SPIKE_MAG_HIGH/
        SPIKE_BURST_MAX/SPIKE_CONTEXT_WINDOW.
    coe_window_min, coe_window_max, coe_min_separation :
        mode='coe' only -- see COE_WINDOW_MIN/MAX/MIN_SEPARATION.
    hybrid_spike_fraction : float -- mode='hybrid' only, fraction of rate as
        spike events (rest as coe). Default 0.5.
    cs_mag_low, cs_mag_high, cs_feature_frac : mode='correlated_shift' only --
        magnitude/feature-share, calibrated separately from spike's (see notes).

    Returns
    -------
    (Dataset, dict) -- mutated train_data and {'mode', 'rate', 'n_flipped'}.
    """
    valid_modes = ('spike', 'random', 'coe', 'hybrid', 'level_shift', 'correlated_shift',
                  'scale', 'noise', 'cutoff', 'contextual', 'speedup') + tuple(MIX_PAIRS)
    if mode not in valid_modes:
        raise ValueError(f"mode must be one of {valid_modes}, got {mode!r}")

    rate = min(max(rate_multiplier, 0.0) * RANDOM_FLIP_BASE_RATE, 1.0)

    if mode == 'spike':
        modified, n_flipped = _inject_point_outliers(
            train_data, rate, seed, spike_types=spike_types,
            mag_low=spike_mag_low, mag_high=spike_mag_high,
            burst_max=spike_burst_max, context_window=spike_context_window,
        )
        return modified, {'mode': 'spike', 'rate': rate, 'n_flipped': n_flipped}

    if mode == 'random':
        modified, n_flipped = _random_point_flip(train_data, rate, seed)
        return modified, {'mode': 'random', 'rate': rate, 'n_flipped': n_flipped}

    if mode == 'level_shift':
        modified, n_flipped = _inject_level_shift(
            train_data, rate, seed, mag_low=spike_mag_low, mag_high=spike_mag_high,
            window_min=coe_window_min, window_max=coe_window_max,
        )
        return modified, {'mode': 'level_shift', 'rate': rate, 'n_flipped': n_flipped}

    if mode == 'correlated_shift':
        # Dedicated cs_mag_low/cs_mag_high/cs_feature_frac, not spike_mag_low/
        # high (spike's magnitude saturates nearly every detector here).
        modified, n_flipped = _inject_correlated_shift(
            train_data, rate, seed, mag_low=cs_mag_low, mag_high=cs_mag_high,
            window_min=coe_window_min, window_max=coe_window_max,
            feature_frac=cs_feature_frac,
        )
        return modified, {'mode': 'correlated_shift', 'rate': rate, 'n_flipped': n_flipped}

    if mode in ('scale', 'noise', 'cutoff', 'contextual', 'speedup'):
        # Goswami top-5 -- each uses its own notion of magnitude, not
        # spike_mag_low/high.
        fn = {
            'scale': _inject_scale, 'noise': _inject_noise, 'cutoff': _inject_cutoff,
            'contextual': _inject_contextual, 'speedup': _inject_speedup,
        }[mode]
        modified, n_flipped = fn(
            train_data, rate, seed,
            window_min=coe_window_min, window_max=coe_window_max,
        )
        return modified, {'mode': mode, 'rate': rate, 'n_flipped': n_flipped}

    if mode in MIX_PAIRS:
        type_a, type_b = MIX_PAIRS[mode]
        modified, n_flipped = _inject_mix(
            train_data, rate, seed, type_a, type_b,
            window_min=coe_window_min, window_max=coe_window_max,
        )
        return modified, {'mode': mode, 'rate': rate, 'n_flipped': n_flipped,
                          'mix_types': (type_a, type_b)}

    if mode == 'hybrid':
        modified, n_flipped = _inject_hybrid(
            train_data, rate, seed, spike_fraction=hybrid_spike_fraction,
            spike_types=spike_types, mag_low=spike_mag_low, mag_high=spike_mag_high,
            burst_max=spike_burst_max, context_window=spike_context_window,
            coe_window_min=coe_window_min, coe_window_max=coe_window_max,
            coe_min_separation=coe_min_separation,
        )
        return modified, {'mode': 'hybrid', 'rate': rate, 'n_flipped': n_flipped,
                          'spike_fraction': hybrid_spike_fraction}

    modified, n_flipped = _inject_window_swap(
        train_data, rate, seed, window_min=coe_window_min,
        window_max=coe_window_max, min_separation=coe_min_separation,
    )
    return modified, {'mode': 'coe', 'rate': rate, 'n_flipped': n_flipped}


# Modes built by inject_train_proxy_anomaly_copies (default rotation).
COPY_MODES = ('spike_point', 'spike_contextual', 'coe', 'correlated_shift',
              'correlated_shift_hf')

# The five Goswami modes among the injection modes of
# experiments/bias_study_protocol.json. They share one rate
# (rate_multiplier * RANDOM_FLIP_BASE_RATE), so they are comparable under min
# aggregation.
GOSWAMI5_MODES = ('scale', 'noise', 'cutoff', 'contextual', 'speedup')


def inject_train_proxy_anomaly_copies_from_modes(
    train_data, anomaly_rate_test, modes=GOSWAMI5_MODES,
    rate_multiplier=1.0, seed=42, **inject_kwargs
):
    """Build one independently-injected deep copy of train_data per entry of
    ``modes``, via inject_train_proxy_anomalies' own single-mode dispatch --
    exactly len(modes) copies, no round-robin padding (unlike
    inject_train_proxy_anomaly_copies/COPY_MODES). Lets the caller
    (optimizer._run_cma, multi_copy branch) aggregate per-mode fitness with
    min/mean, same as the COPY_MODES pool.

    Parameters
    ----------
    train_data : Dataset -- real train split (assumed single-class). Left
        UNMODIFIED (only deep copies are mutated).
    anomaly_rate_test : float -- passed through to each injection call.
    modes : sequence of str -- one of inject_train_proxy_anomalies' own
        ``mode`` values per copy. Default GOSWAMI5_MODES.
    rate_multiplier : float -- scales RANDOM_FLIP_BASE_RATE for every copy.
    seed : int -- base seed; copy i uses seed + i.
    inject_kwargs : passed through to inject_train_proxy_anomalies (e.g.
        coe_window_min/max, which the Goswami-5 modes use for their window).

    Returns
    -------
    list of (Dataset, dict) -- one (injected_copy, info) pair per mode, in
    order. info is inject_train_proxy_anomalies' own {'mode', 'rate',
    'n_flipped'} plus 'copy_mode' (== the modes[] entry, for parity with
    inject_train_proxy_anomaly_copies' info).
    """
    results = []
    for i, mode in enumerate(modes):
        entity_copy = deepcopy(train_data)
        modified, info = inject_train_proxy_anomalies(
            entity_copy, anomaly_rate_test, rate_multiplier=rate_multiplier,
            seed=seed + i, mode=mode, **inject_kwargs,
        )
        info = dict(info, copy_mode=mode)
        results.append((modified, info))
    return results


def inject_train_proxy_anomaly_copies(
    train_data,
    anomaly_rate_test,
    rate_multiplier=1.0,
    seed=42,
    modes=COPY_MODES,
    pool_size=None,
    spike_mag_low=SPIKE_MAG_LOW,
    spike_mag_high=SPIKE_MAG_HIGH,
    spike_burst_max=SPIKE_BURST_MAX,
    spike_context_window=SPIKE_CONTEXT_WINDOW,
    coe_window_min=COE_WINDOW_MIN,
    coe_window_max=COE_WINDOW_MAX,
    coe_min_separation=COE_MIN_SEPARATION,
):
    """Build one independently-injected deep copy of train_data per pool
    slot, cycling round-robin through modes, each copy a single, undiluted
    proxy-anomaly type -- lets the caller (optimizer._run_cma) take the
    MINIMUM fitness across copies instead of one pooled number.

    Parameters
    ----------
    train_data : Dataset -- real train split (assumed single-class). Left
        UNMODIFIED (only deep copies are mutated).
    anomaly_rate_test : float -- passed through to each injection call.
    rate_multiplier : float -- scales RANDOM_FLIP_BASE_RATE for every copy.
    seed : int -- base seed; copy i uses seed + i.
    modes : sequence of {'spike_point', 'spike_contextual', 'coe', 'level_shift',
        'correlated_shift', 'correlated_shift_hf'} -- which single-type copies
        to cycle through. Default COPY_MODES.
    pool_size : int, optional -- total copies to build, cycling modes
        round-robin (e.g. pool_size=9 with 3 modes -> 3 seeds each). Default
        None -> len(modes) (one copy per mode).
    spike_mag_low, spike_mag_high, spike_burst_max, spike_context_window :
        passed through to the spike_point/spike_contextual copies.
    coe_window_min, coe_window_max, coe_min_separation :
        passed through to the coe copy.

    Returns
    -------
    list of (Dataset, dict) -- one (injected_copy, info) pair per pool slot,
    in build order. info adds 'copy_mode' (the modes[] entry) alongside the
    usual {'mode', 'rate', 'n_flipped'} (both spike_point/spike_contextual
    report info['mode'] == 'spike').
    """
    valid = {'spike_point', 'spike_contextual', 'coe', 'level_shift', 'correlated_shift',
              'correlated_shift_hf'}
    bad = [m for m in modes if m not in valid]
    if bad:
        raise ValueError(f"modes entries must be one of {sorted(valid)}, got {bad!r}")
    if pool_size is None:
        pool_size = len(modes)

    # Spike copies get the aggressive rate cut; coe keeps its original rate
    # (see COPY_SPIKE_RATE_MULTIPLIER/COPY_COE_RATE_MULTIPLIER above).
    spike_rate_multiplier = rate_multiplier * COPY_SPIKE_RATE_MULTIPLIER
    coe_rate_multiplier = rate_multiplier * COPY_COE_RATE_MULTIPLIER

    results = []
    for i in range(pool_size):
        copy_mode = modes[i % len(modes)]
        entity_copy = deepcopy(train_data)
        copy_seed = seed + i
        if copy_mode == 'spike_point':
            modified, info = inject_train_proxy_anomalies(
                entity_copy, anomaly_rate_test, rate_multiplier=spike_rate_multiplier,
                seed=copy_seed, mode='spike', spike_types=('point',),
                spike_mag_low=spike_mag_low, spike_mag_high=spike_mag_high,
                spike_burst_max=spike_burst_max, spike_context_window=spike_context_window,
            )
        elif copy_mode == 'spike_contextual':
            modified, info = inject_train_proxy_anomalies(
                entity_copy, anomaly_rate_test, rate_multiplier=spike_rate_multiplier,
                seed=copy_seed, mode='spike', spike_types=('contextual',),
                spike_mag_low=spike_mag_low, spike_mag_high=spike_mag_high,
                spike_burst_max=spike_burst_max, spike_context_window=spike_context_window,
            )
        elif copy_mode == 'coe':
            modified, info = inject_train_proxy_anomalies(
                entity_copy, anomaly_rate_test, rate_multiplier=coe_rate_multiplier,
                seed=copy_seed, mode='coe',
                coe_window_min=coe_window_min, coe_window_max=coe_window_max,
                coe_min_separation=coe_min_separation,
            )
        elif copy_mode == 'level_shift':
            modified, info = inject_train_proxy_anomalies(
                entity_copy, anomaly_rate_test, rate_multiplier=spike_rate_multiplier,
                seed=copy_seed, mode='level_shift',
                spike_mag_low=spike_mag_low, spike_mag_high=spike_mag_high,
                coe_window_min=coe_window_min, coe_window_max=coe_window_max,
            )
        elif copy_mode == 'correlated_shift':
            # correlated_shift uses inject_train_proxy_anomalies' own cs_mag_low/high
            # defaults.
            modified, info = inject_train_proxy_anomalies(
                entity_copy, anomaly_rate_test, rate_multiplier=spike_rate_multiplier,
                seed=copy_seed, mode='correlated_shift',
                coe_window_min=coe_window_min, coe_window_max=coe_window_max,
            )
        else:  # 'correlated_shift_hf' -- own rate/magnitude (CS_HF_MAG_LOW/HIGH,
            # COPY_CS_HF_RATE_MULTIPLIER), not the plain correlated_shift copy's
            # dampened calibration.
            cs_hf_rate_multiplier = rate_multiplier * COPY_CS_HF_RATE_MULTIPLIER
            modified, info = inject_train_proxy_anomalies(
                entity_copy, anomaly_rate_test, rate_multiplier=cs_hf_rate_multiplier,
                seed=copy_seed, mode='correlated_shift',
                cs_mag_low=CS_HF_MAG_LOW, cs_mag_high=CS_HF_MAG_HIGH,
                coe_window_min=coe_window_min, coe_window_max=coe_window_max,
            )
        info = dict(info, copy_mode=copy_mode)
        results.append((modified, info))
    return results
