import csv
import os
import re
import shutil
from typing import List, Optional, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler

from shared.datasets.dataset import Entity, Dataset
from shared.utils.data_utils import download_file

#
MACHINES = ['machine-1-1', 'machine-1-2', 'machine-1-3', 'machine-1-4', 'machine-1-5', 'machine-1-6', 'machine-1-7',
            'machine-1-8',
            'machine-2-1', 'machine-2-2', 'machine-2-3', 'machine-2-4', 'machine-2-5', 'machine-2-6', 'machine-2-7',
            'machine-2-8', 'machine-2-9',
            'machine-3-1', 'machine-3-2', 'machine-3-3', 'machine-3-4', 'machine-3-5', 'machine-3-6', 'machine-3-7',
            'machine-3-8', 'machine-3-9',
            'machine-3-10', 'machine-3-11']

# SKAB entities live under <dataset_path>/SKAB/{category}/{file}.csv;
# anomaly-free/anomaly-free.csv is the one all-normal recording (no anomaly/
# changepoint columns) the official benchmark provides for training. Entity
# names are '{category}-{file stem}' (e.g. 'valve1-0') since filenames repeat
# across categories (valve1/0.csv and valve2/0.csv both exist).
SKAB_CATEGORIES = ['valve1', 'valve2', 'other']

# Data URIs
SMD_URL = 'https://raw.githubusercontent.com/NetManAIOps/OmniAnomaly/master/ServerMachineDataset'
NASA_DATA_URI = r'https://s3-us-west-2.amazonaws.com/telemanom/data.zip'
NASA_LABELS_URI = r'https://raw.githubusercontent.com/khundman/telemanom/master/labeled_anomalies.csv'
ANOMALY_ARCHIVE_URI = r'https://www.cs.ucr.edu/~eamonn/time_series_data_2018/UCR_TimeSeriesAnomalyDatasets2021.zip'
VALID_DATASETS = ['msl', 'smap', 'smd', 'anomaly_archive', 'swat', 'synthetic', 'skab', 'apple',
                  'ucr-med', 'ucr-env', 'ucr-ind', 'tsb-ad-m']

# TSB-AD-M (multivariate half of the TSB-AutoAD benchmark, 200 series across
# 17 sources) filenames encode the benchmark's own recommended train/test cut
# and the index of the first labeled anomaly:
# '<idx>_<source>_id_<sid>_<domain>_tr_<train_end>_1st_<first_anomaly_idx>.csv'
# -- see load_tsb_ad_m.
TSB_AD_M_NAME_RE = re.compile(
    r'^\d+_([A-Za-z0-9]+)_id_\d+_(\w+)_tr_(\d+)_1st_(\d+)$'
)

# UCR Anomaly Archive split by application domain (as in the RAMSeS paper);
# same file format as Anomaly_Archive.
ANOMALY_ARCHIVE_SUBSETS = {
    'ucr-med': 'UCR-Med',
    'ucr-env': 'UCR-Env',
    'ucr-ind': 'UCR-Ind',
}

# Preferred label columns for load_csv_file: SKAB ends in ...,anomaly,changepoint,
# so a named label column wins over the last column.
LABEL_COLUMN_NAMES = ('anomaly', 'label', 'is_anomaly', 'class')


def load_data(dataset: str, group: str, entities: Union[str, List[str]], downsampling: float = None,
              min_length: float = None, root_dir: str = './data', normalize: bool = True, verbose: bool = True):
    """Function to load TS anomaly detection datasets.
    Parameters
    ----------
    dataset: str
        Name of the dataset.
    group: str
        The train or test split.
    entities: Union[str, List[str]]
        Entities to load from the dataset.
    downsampling: Optional[float]
        Whether and the extent to downsample the data.
    root_dir: str
        Path to the directory where the datasets are stored.
    normalize: bool
        Whether to normalize Y.
    verbose: bool
        Controls verbosity
    """
    dataset = dataset.lower()
    # Handle aliases
    if dataset == 'servermachinedataset':
        dataset = 'smd'
    
    if dataset == 'smd':
        return load_smd(group=group, machines=entities, downsampling=downsampling, root_dir=root_dir,
                        normalize=normalize, verbose=verbose)
    elif dataset == 'nasa':
        # group, root_dir, dataset, entity, normalize = True, verbose = True)
        return load_any_dataset(group=group, root_dir=root_dir, dataset=dataset, entity=entities,
                                normalize=normalize, verbose=verbose)
    elif dataset == 'skab':
        return load_skab(group=group, entities=entities, downsampling=downsampling, root_dir=root_dir,
                         normalize=normalize, verbose=verbose)
    elif dataset == 'smap':
        return load_smap(group=group, channels=entities, downsampling=downsampling, root_dir=root_dir,
                         normalize=normalize, verbose=verbose)
    elif dataset == 'anomaly_archive':
        return load_anomaly_archive(group=group, datasets=entities, downsampling=downsampling, min_length=min_length,
                                    root_dir=root_dir, normalize=normalize, verbose=verbose)
    elif dataset in ANOMALY_ARCHIVE_SUBSETS:
        return load_anomaly_archive(group=group, datasets=entities, downsampling=downsampling, min_length=min_length,
                                    root_dir=root_dir, normalize=normalize, verbose=verbose,
                                    folder_name=ANOMALY_ARCHIVE_SUBSETS[dataset])
    elif dataset == 'tsb-ad-m':
        return load_tsb_ad_m(group=group, entities=entities, downsampling=downsampling, root_dir=root_dir,
                             normalize=normalize, verbose=verbose)
    elif dataset == 'swat':
        return load_swat(group=group, entities=entities, downsampling=downsampling, root_dir=root_dir,
                         normalize=normalize, verbose=verbose)
    elif dataset == 'wadi':
        return load_wadi(group=group, entities=entities, downsampling=downsampling, root_dir=root_dir,
                         normalize=normalize, verbose=verbose)
    elif dataset == 'synthetic':
        raise NotImplementedError()
    else:
        return load_any_dataset(group=group, root_dir=root_dir, dataset=dataset, entity=entities,
                                normalize=normalize, verbose=verbose)


def detect_delimiter(file_path):
    """
    Detects the delimiter of a CSV file by reading its first row.
    :param file_path: Path to the CSV file.
    :return: The detected delimiter.
    """
    with open(file_path, 'r', newline='', encoding='utf-8') as csvfile:
        # Read the first line and detect delimiter
        sniffer = csv.Sniffer()
        delimiter = sniffer.sniff(csvfile.readline()).delimiter
    return delimiter


def load_csv_file(data_path: str, name_of_data: str, group: str, normalize: bool, verbose: bool):
    scaler = MinMaxScaler()
    entities = []
    delimiter = detect_delimiter(data_path)
    df = pd.read_csv(data_path, delimiter=delimiter, parse_dates=True)
    date_column_name = df.columns[0]
    df.set_index(date_column_name, inplace=True)

    # Check if last column is binary (anomaly labels)
    last_col = df.iloc[:, -1]
    is_binary_label = set(last_col.unique()).issubset({0, 1, 0.0, 1.0})

    if is_binary_label:
        # Prefer a named label column (LABEL_COLUMN_NAMES) over the last
        # column: in SKAB the last column is 'changepoint' and the fault
        # labels are in 'anomaly'. X drops only the last column, so the input
        # width matches the trained models.
        named_label_cols = [c for c in df.columns[:-1] if c.strip().lower() in LABEL_COLUMN_NAMES]
        labels = df[named_label_cols[0]].values if named_label_cols else last_col.values
        X = df.iloc[:, :-1].values.T  # All columns except last
    else:
        # No labels column, use all columns as features
        labels = None
        X = df.values.T  # Shape: (n_features, n_timestamps)
    
    n_features, n_timestamps = X.shape
    
    # Sequential split: first 80% for training, last 20% for testing
    train_end = int(n_timestamps * 0.8)
    X_train = X[:, :train_end]
    X_test = X[:, train_end:]
    
    # Split labels if they exist
    if labels is not None:
        labels_train = labels[:train_end]
        labels_test = labels[train_end:]
    else:
        labels_train = None
        labels_test = None
    
    if group == 'train':
        name = f'{name_of_data}-train'
        if normalize:
            scaler.fit(X_train.T)  # Fit on training data
            Y = scaler.transform(X_train.T).T
        else:
            Y = X_train
        entity = Entity(Y=Y, name=name_of_data, verbose=verbose)
        # Add labels if available
        if labels_train is not None:
            entity.labels = labels_train
        entities.append(entity)

    elif group == 'test':
        name = f'{name_of_data}-test'
        if normalize:
            # IMPORTANT: Fit scaler on TRAINING data, then transform TEST data
            scaler.fit(X_train.T)
            Y = scaler.transform(X_test.T).T
        else:
            Y = X_test

        entity = Entity(Y=Y, name=name_of_data, verbose=verbose)
        # Add labels if available
        if labels_test is not None:
            entity.labels = labels_test
        entities.append(entity)
    dataset = Dataset(entities=entities, name=name, verbose=verbose)

    return dataset


def load_any_dataset(group, root_dir, dataset, entity, normalize=True, verbose=True):
    # Resolve the on-disk dataset directory name case-insensitively (load_data()
    # lowercases `dataset`, but directories like 'SKAB' are stored uppercase)
    try:
        dataset = next(d for d in os.listdir(root_dir) if d.lower() == dataset.lower())
    except (StopIteration, FileNotFoundError):
        pass

    if isinstance(entity, list):
        data_path = f'{root_dir}/{dataset}/{entity[0]}'
    else:
        data_path = f'{root_dir}/{dataset}/{entity}'
    
    # Check for .csv file first
    if os.path.isfile(f'{data_path}.csv'):
        dataset = load_csv_file(f'{data_path}.csv', entity, group, normalize, verbose)
    # Check for .txt file (for SMD and similar datasets)
    elif os.path.isfile(f'{data_path}.txt'):
        dataset = load_csv_file(f'{data_path}.txt', entity, group, normalize, verbose)
    # If neither exists, look for files in a directory
    else:
        # Try to find csv files in directory
        if os.path.isdir(data_path):
            csv_files = [os.path.join(data_path, file) for file in os.listdir(data_path) if file.lower().endswith('.csv')]
            if len(csv_files) > 1:
                raise Exception("Exceeded the number of allowed .csv files. Only 1 csv file should be present")
            elif len(csv_files) == 1:
                dataset = load_csv_file(csv_files[0], entity, group, normalize, verbose)
            else:
                raise FileNotFoundError(f"No .csv or .txt file found at {data_path}")
        else:
            raise FileNotFoundError(f"Data path not found: {data_path}")

    return dataset


def load_smd(group, machines=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    # NOTE: The SMD dataset is normalized and therefore we do not need normalize it further. The normalize parameter is for input compatibility.
    if machines is None:
        machines = MACHINES

    if isinstance(machines, str):
        machines = [machines]

    root_dir = f'{root_dir}/SMD'

    # Download data
    for machine in machines:

        if not os.path.exists(f'{root_dir}/train/{machine}.txt'):
            download_file(filename=f'{machine}.txt',
                          directory=f'{root_dir}/train',
                          source_url=f'{SMD_URL}/train/{machine}.txt')

        if not os.path.exists(f'{root_dir}/test/{machine}.txt'):
            download_file(filename=f'{machine}.txt',
                          directory=f'{root_dir}/test',
                          source_url=f'{SMD_URL}/test/{machine}.txt')

        if not os.path.exists(f'{root_dir}/test_label/{machine}.txt'):
            download_file(filename=f'{machine}.txt',
                          directory=f'{root_dir}/test_label',
                          source_url=f'{SMD_URL}/test_label/{machine}.txt')

    # Load data
    entities = []
    for machine in machines:
        if group == 'train':
            name = 'smd-train'
            train_file = f'{root_dir}/train/{machine}.txt'
            Y = np.loadtxt(train_file, delimiter=',').T

            # Downsampling
            if downsampling is not None:
                n_features, n_t = Y.shape

                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))

                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)

            entity = Entity(Y=Y, name=machine, verbose=verbose)
            entities.append(entity)

        elif group == 'test':
            name = 'smd-test'
            test_file = f'{root_dir}/test/{machine}.txt'
            label_file = f'{root_dir}/test_label/{machine}.txt'

            Y = np.loadtxt(test_file, delimiter=',').T
            labels = np.loadtxt(label_file, delimiter=',')

            # Downsampling
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling

                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                labels = np.pad(labels, (right_padding, 0))

                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
                labels = labels.reshape(labels.shape[0] // downsampling, downsampling).max(axis=1)

            labels = labels[None, :]
            entity = Entity(Y=Y, name=machine, labels=labels, verbose=verbose)
            entities.append(entity)

    smd = Dataset(entities=entities, name=name, verbose=verbose)

    return smd


def _skab_entities(root_dir):
    """All '{category}-{file stem}' entity names discoverable under SKAB/."""
    entities = []
    base = f'{root_dir}/SKAB'
    for category in SKAB_CATEGORIES:
        cat_dir = f'{base}/{category}'
        if not os.path.isdir(cat_dir):
            continue
        for f in sorted(os.listdir(cat_dir)):
            if f.endswith('.csv'):
                entities.append(f'{category}-{f[:-4]}')
    return sorted(entities)


def load_skab(group, entities=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    """Load SKAB entities against the official anomaly-free baseline.

    Every entity trains on the same shared anomaly-free/anomaly-free.csv
    recording (the only file in the benchmark that is 100% normal throughout)
    rather than splitting a fault file itself into train/test -- SKAB's own
    fault files are "part normal, part anomalous" by design (see the SKAB
    paper/README), so a positional split would silently mix real anomalies
    into train. Test is the entity's own fault file in full, with its real
    'anomaly' column as labels.
    """
    if entities is None:
        entities = _skab_entities(root_dir)
    if isinstance(entities, str):
        entities = [entities]

    anomaly_free_path = f'{root_dir}/SKAB/anomaly-free/anomaly-free.csv'
    af_delimiter = detect_delimiter(anomaly_free_path)
    af_df = pd.read_csv(anomaly_free_path, delimiter=af_delimiter, parse_dates=True)
    af_df.set_index(af_df.columns[0], inplace=True)
    X_train = af_df.values.T  # (features, time), shared across every entity

    out_entities = []
    name = f'skab-{group}'
    for entity in entities:
        category, _, stem = entity.partition('-')
        file_path = f'{root_dir}/SKAB/{category}/{stem}.csv'
        delimiter = detect_delimiter(file_path)
        df = pd.read_csv(file_path, delimiter=delimiter, parse_dates=True)
        df.set_index(df.columns[0], inplace=True)
        labels = df['anomaly'].values
        X_test = df.drop(columns=['anomaly', 'changepoint']).values.T

        scaler = MinMaxScaler()
        if normalize:
            scaler.fit(X_train.T)

        if group == 'train':
            Y = scaler.transform(X_train.T).T if normalize else X_train

            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)

            out_entities.append(Entity(Y=Y, name=entity, verbose=verbose))

        elif group == 'test':
            Y = scaler.transform(X_test.T).T if normalize else X_test
            entity_labels = labels

            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                entity_labels = np.pad(entity_labels, (right_padding, 0))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
                entity_labels = entity_labels.reshape(entity_labels.shape[0] // downsampling, downsampling).max(axis=1)

            out_entities.append(Entity(Y=Y, name=entity, labels=entity_labels[None, :], verbose=verbose))

    return Dataset(entities=out_entities, name=name, verbose=verbose)


def load_tsb_ad_m(group, entities=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    """Load TSB-AD-M entities (flat 'TSB-AD-M/<entity>.csv' files, one row per
    timestamp, trailing 'Label' column) -- see TSB_AD_M_NAME_RE for the
    filename convention. The benchmark's own recommended train/test cut
    (parsed from the filename, 'tr_<n>') decides the split, not a positional
    80/20 like load_csv_file -- several entities' first anomaly falls before
    or well after the 80% mark, so a positional split would silently mix
    anomalies into train (or waste anomaly-free tail as test).
    """
    base = f'{root_dir}/TSB-AD-M'
    if entities is None:
        entities = sorted(f[:-4] for f in os.listdir(base) if f.endswith('.csv'))
    if isinstance(entities, str):
        entities = [entities]

    out_entities = []
    name = f'tsb-ad-m-{group}'
    for entity in entities:
        m = TSB_AD_M_NAME_RE.match(entity)
        if not m:
            raise ValueError(f"entity {entity!r} doesn't match the TSB-AD-M filename convention")
        train_end = int(m.group(3))

        df = pd.read_csv(f'{base}/{entity}.csv')
        labels_all = df['Label'].to_numpy(dtype=np.float64)
        X_all = df.drop(columns=['Label']).to_numpy(dtype=np.float64).T  # (features, time)
        n_time = X_all.shape[1]
        train_end = min(train_end, n_time)

        X_train = X_all[:, :train_end]
        X_test = X_all[:, train_end:]
        labels_test = labels_all[train_end:]

        scaler = MinMaxScaler()
        if normalize:
            scaler.fit(X_train.T)

        if group == 'train':
            Y = scaler.transform(X_train.T).T if normalize else X_train
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
            out_entities.append(Entity(Y=Y, name=entity, verbose=verbose))

        elif group == 'test':
            Y = scaler.transform(X_test.T).T if normalize else X_test
            entity_labels = labels_test
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                entity_labels = np.pad(entity_labels, (right_padding, 0))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
                entity_labels = entity_labels.reshape(entity_labels.shape[0] // downsampling, downsampling).max(axis=1)
            out_entities.append(Entity(Y=Y, name=entity, labels=entity_labels[None, :], verbose=verbose))

    return Dataset(entities=out_entities, name=name, verbose=verbose)


def download_nasa(root_dir='./data'):
    """Convenience function to download the NASA data
    """
    # Download the data
    download_file(filename=f'NASA',
                  directory=root_dir,
                  source_url=NASA_DATA_URI,
                  decompress=True)

    # Reorganising the data
    os.remove(os.path.join(root_dir, 'NASA'))  # Remove the NASA file
    shutil.rmtree(os.path.join(root_dir, 'data', '2018-05-19_15.00.10'))  # Remove unnecessary directories
    shutil.move(src=os.path.join(root_dir, 'data', 'train'), dst=root_dir)  # Remove unnessary folder structure
    shutil.move(src=os.path.join(root_dir, 'data', 'test'), dst=root_dir)  # Remove unnessary folder structure
    shutil.rmtree(os.path.join(root_dir, 'data'))  # Remove unnecessary directories

    # Download the meta-data file
    download_file(filename=f'labeled_anomalies.csv',
                  directory=os.path.join(root_dir),
                  source_url=NASA_LABELS_URI,
                  decompress=False)


def load_msl(group, channels=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    return _load_nasa(group=group, spacecraft='MSL', channels=channels, downsampling=downsampling, root_dir=root_dir,
                      normalize=normalize, verbose=verbose)


def load_smap(group, channels=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    return _load_nasa(group=group, spacecraft='SMAP', channels=channels, downsampling=downsampling, root_dir=root_dir,
                      normalize=normalize, verbose=verbose)


def _load_nasa(group, spacecraft, channels=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    root_dir = f'{root_dir}/NASA'
    if not os.path.exists(f'{root_dir}'): download_nasa(root_dir=root_dir)
    meta_data = pd.read_csv(f'{root_dir}/labeled_anomalies.csv')

    CHANNEL_IDS = list(meta_data.loc[meta_data['spacecraft'] == spacecraft]['chan_id'].values)
    if verbose:
        print(f'Number of Entities: {len(CHANNEL_IDS)}')

    if channels is None: channels = CHANNEL_IDS

    if isinstance(channels, str):
        channels = [channels]

    entities = []
    for channel_id in channels:
        if normalize:
            with open(f'{root_dir}/train/{channel_id}.npy', 'rb') as f:
                Y = np.load(f)  # Transpose dataset
            scaler = MinMaxScaler()
            scaler.fit(Y)

        if group == 'train':
            name = f'{spacecraft}-train'
            with open(f'{root_dir}/train/{channel_id}.npy', 'rb') as f:
                Y = np.load(f).T  # Transpose dataset

            if normalize:
                Y = scaler.transform(Y.T).T

            # Downsampling
            if downsampling is not None:
                n_features, n_t = Y.shape

                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))

                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)

            entity = Entity(Y=Y[0, :].reshape((1, -1)), X=Y[1:, :], name=channel_id, verbose=verbose)
            entities.append(entity)

        elif group == 'test':
            name = f'{spacecraft}-test'
            with open(f'{root_dir}/test/{channel_id}.npy', 'rb') as f:
                Y = np.load(f).T  # Transpose dataset

            if normalize:
                Y = scaler.transform(Y.T).T

            # Label the data
            labels = np.zeros(Y.shape[1])
            anomalous_sequences = eval(meta_data.loc[meta_data['chan_id'] == channel_id]['anomaly_sequences'].values[0])
            if verbose: print('Anomalous sequences:', anomalous_sequences)

            for interval in anomalous_sequences:
                labels[interval[0]:interval[1]] = 1

            # Downsampling
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling

                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                labels = np.pad(labels, (right_padding, 0))

                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
                labels = labels.reshape(labels.shape[0] // downsampling, downsampling).max(axis=1)

            labels = labels[None, :]
            entity = Entity(Y=Y[0, :].reshape((1, -1)), X=Y[1:, :], name=channel_id, labels=labels, verbose=verbose)
            entities.append(entity)

    data = Dataset(entities=entities, name=name, verbose=verbose)

    return data


def download_anomaly_archive(root_dir='./data'):
    """Convenience function to download the Timeseries Anomaly Archive datasets
    """
    # Download the data
    download_file(filename=f'AnomalyArchive',
                  directory=root_dir,
                  source_url=ANOMALY_ARCHIVE_URI,
                  decompress=True)

    # Reorganising the data
    shutil.move(
        src=f'{root_dir}/AnomalyDatasets_2021/UCR_TimeSeriesAnomalyDatasets2021/FilesAreInHere/UCR_Anomaly_FullData',
        dst=root_dir)
    os.remove(os.path.join(root_dir, 'AnomalyArchive'))
    shutil.rmtree(os.path.join(root_dir, 'AnomalyDatasets_2021'))
    shutil.move(src=f'{root_dir}/UCR_Anomaly_FullData',
                dst=f'{root_dir}/AnomalyArchive')


def load_anomaly_archive(group, datasets=None, downsampling=None, min_length=None, root_dir='./data', normalize=True,
                         verbose=True, folder_name='Anomaly_Archive'):
    if not os.path.exists(f'{root_dir}/{folder_name}/'):
        if folder_name == 'Anomaly_Archive':
            download_anomaly_archive(root_dir=root_dir)
        else:
            raise FileNotFoundError(
                f"{root_dir}/{folder_name}/ not found. This is a domain subset of "
                f"Anomaly_Archive (see ANOMALY_ARCHIVE_SUBSETS) and has no download "
                f"source of its own -- it must already exist on disk."
            )
    ANOMALY_ARCHIVE_ENTITIES = ['_'.join(e.split('_')[:4]) for e in
                                os.listdir(os.path.join(root_dir, folder_name))]
    ANOMALY_ARCHIVE_ENTITIES = sorted(ANOMALY_ARCHIVE_ENTITIES)

    if datasets is None: datasets = ANOMALY_ARCHIVE_ENTITIES
    if verbose: print(f'Number of datasets: {len(datasets)}')

    entities = []
    for file in os.listdir(os.path.join(root_dir, folder_name)):

        downsampling_entity = downsampling
        if '_'.join(file.split('_')[:4]) in datasets or file.split('.')[0] in datasets:
            with open(os.path.join(root_dir, folder_name, file)) as f:
                Y = f.readlines()
                if len(Y) == 1:
                    Y = Y[0].strip()
                    Y = np.array([eval(y) for y in Y.split(" ") if len(y) > 1]).reshape((1, -1))
                elif len(Y) > 1:
                    Y = np.array([eval(y.strip()) for y in Y]).reshape((1, -1))

            fields = file.split('_')
            meta_data = {
                'name': '_'.join(fields[:4]),
                'train_end': int(fields[4]),
                'anomaly_start_in_test': int(fields[5]) - int(fields[4]),
                'anomaly_end_in_test': int(fields[6][:-4]) - int(fields[4]),
            }
            if verbose:
                print(f'Entity meta-data: {meta_data}')

            if normalize:
                Y_train = Y[0, 0:meta_data['train_end']].reshape((-1, 1))
                scaler = MinMaxScaler()
                scaler.fit(Y_train)
                Y = scaler.transform(Y.T).T

            n_time = Y.shape[-1]
            len_train = meta_data['train_end']
            len_test = n_time - len_train

            # No downsampling if n_time < min_length
            if (downsampling_entity is not None) and (min_length is not None):

                if (len_train // downsampling_entity < min_length) or (len_test // downsampling_entity < min_length):
                    downsampling_entity = None

            if group == 'train':
                name = f"{meta_data['name']}-train"
                Y = Y[0, 0:meta_data['train_end']].reshape((1, -1))

                # Downsampling
                if downsampling_entity is not None:
                    n_features, n_t = Y.shape

                    right_padding = downsampling_entity - n_t % downsampling_entity
                    Y = np.pad(Y, ((0, 0), (right_padding, 0)))

                    Y = Y.reshape(n_features, Y.shape[-1] // downsampling_entity, downsampling_entity).max(axis=2)

                entity = Entity(Y=Y.reshape((1, -1)), name=meta_data['name'], verbose=verbose)
                entities.append(entity)

            elif group == 'test':
                name = f"{meta_data['name']}-test"
                Y = Y[0, meta_data['train_end']:].reshape((1, -1))

                # Label the data
                labels = np.zeros(Y.shape[1])
                labels[meta_data['anomaly_start_in_test']:meta_data['anomaly_end_in_test']] = 1

                # Downsampling
                if downsampling_entity is not None:
                    n_features, n_t = Y.shape
                    right_padding = downsampling_entity - n_t % downsampling_entity

                    Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                    labels = np.pad(labels, (right_padding, 0))

                    Y = Y.reshape(n_features, Y.shape[-1] // downsampling_entity, downsampling_entity).max(axis=2)
                    labels = labels.reshape(labels.shape[0] // downsampling_entity, downsampling_entity).max(axis=1)

                labels = labels[None, :]
                entity = Entity(Y=Y.reshape((1, -1)), name=meta_data['name'], labels=labels, verbose=verbose)
                entities.append(entity)

    if not entities:
        raise ValueError(
            f"No Anomaly_Archive entity matched {datasets!r} for group={group!r}. "
            f"Entity names are the first 4 underscore-separated fields of the "
            f"filename, e.g. {ANOMALY_ARCHIVE_ENTITIES[0]!r}."
        )

    data = Dataset(entities=entities, name=name, verbose=verbose)
    print(data)
    return data


def load_synthetic():
    pass


def load_swat(group, entities=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    """SWaT (Secure Water Treatment testbed, iTrust SUTD) -- real physical
    plant, real launched cyber-physical attacks, not simulated. Chunked into
    multiple sub-entities (swat-01..swat-NN) around well-separated attack
    clusters from the single continuous Dec-2015 attack run; each chunk gets
    its own clean training prefix. Same file layout/convention as load_smd
    (train/test/test_label .txt, comma-delimited), already on its native
    numeric scale (normalize accepted for interface compatibility only).
    """
    if entities is None:
        entities = sorted(
            os.path.splitext(f)[0] for f in os.listdir(f'{root_dir}/SWAT/train')
        )
    if isinstance(entities, str):
        entities = [entities]

    ds_root = f'{root_dir}/SWAT'
    out_entities = []
    for ent in entities:
        if group == 'train':
            name = 'swat-train'
            Y = np.loadtxt(f'{ds_root}/train/{ent}.txt', delimiter=',').T
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
            out_entities.append(Entity(Y=Y, name=ent, verbose=verbose))
        elif group == 'test':
            name = 'swat-test'
            Y = np.loadtxt(f'{ds_root}/test/{ent}.txt', delimiter=',').T
            labels = np.loadtxt(f'{ds_root}/test_label/{ent}.txt', delimiter=',')
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                labels = np.pad(labels, (right_padding, 0))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
                labels = labels.reshape(labels.shape[0] // downsampling, downsampling).max(axis=1)
            labels = labels[None, :]
            out_entities.append(Entity(Y=Y, name=ent, labels=labels, verbose=verbose))
    return Dataset(entities=out_entities, name=name, verbose=verbose)


def load_wadi(group, entities=None, downsampling=None, root_dir='./data', normalize=True, verbose=True):
    """WADI (Water Distribution testbed, iTrust SUTD) -- real physical
    plant, real launched cyber-physical attacks. Chunked into sub-entities
    (wadi-01..wadi-NN) the same way as load_swat -- see that docstring.
    """
    if entities is None:
        entities = sorted(
            os.path.splitext(f)[0] for f in os.listdir(f'{root_dir}/WADI/train')
        )
    if isinstance(entities, str):
        entities = [entities]

    ds_root = f'{root_dir}/WADI'
    out_entities = []
    for ent in entities:
        if group == 'train':
            name = 'wadi-train'
            Y = np.loadtxt(f'{ds_root}/train/{ent}.txt', delimiter=',').T
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
            out_entities.append(Entity(Y=Y, name=ent, verbose=verbose))
        elif group == 'test':
            name = 'wadi-test'
            Y = np.loadtxt(f'{ds_root}/test/{ent}.txt', delimiter=',').T
            labels = np.loadtxt(f'{ds_root}/test_label/{ent}.txt', delimiter=',')
            if downsampling is not None:
                n_features, n_t = Y.shape
                right_padding = downsampling - n_t % downsampling
                Y = np.pad(Y, ((0, 0), (right_padding, 0)))
                labels = np.pad(labels, (right_padding, 0))
                Y = Y.reshape(n_features, Y.shape[-1] // downsampling, downsampling).max(axis=2)
                labels = labels.reshape(labels.shape[0] // downsampling, downsampling).max(axis=1)
            labels = labels[None, :]
            out_entities.append(Entity(Y=Y, name=ent, labels=labels, verbose=verbose))
    return Dataset(entities=out_entities, name=name, verbose=verbose)
