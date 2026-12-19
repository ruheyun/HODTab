import json
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from ucimlrepo import fetch_ucirepo
from configs.default import get_config


def get_data(data_name, **kwargs):
    if data_name == 'default':
        return default(**kwargs)
    else:
        raise ValueError('dataset is not support')

def default(**kwargs):
    # fetch dataset 
    default_of_credit_card_clients = fetch_ucirepo(id=350) 
    
    # data (as pandas dataframes) 
    X = default_of_credit_card_clients.data.features 
    y = default_of_credit_card_clients.data.targets 

    cols = default_of_credit_card_clients.variables
    X.columns = cols[cols["name"].isin(X.columns)]["description"].to_list()
    y.columns = ['Label']

    return X, y


def get_column_stats(X, y=None, num_cols=None, cat_cols=None):
    if num_cols is None or cat_cols is None:
        raise ValueError('num_cols and cat_cols must be provided')

    stats = {}

    for col in X.columns:
        series = X[col]
        if col in num_cols:
            stats[col] = {
                'type': 'numeric',
                'dtype': str(series.dtype),
                'min': float(series.min()),
                'max': float(series.max()),
            }
        elif col in cat_cols:
            stats[col] = {
                'type': 'categorical',
                'dtype': str(series.dtype),
                'n_categories': int(series.nunique()),
                'categories': sorted(series.dropna().unique().tolist()),
            }
        else:
            stats[col] = {'type': 'unknown'}

    if y is not None:
        col = y.columns[0] if hasattr(y, 'columns') else 'y'
        series = y[col] if hasattr(y, 'columns') else y
        stats[col] = {
            'type': 'categorical',
            'dtype': str(series.dtype),
            'n_categories': int(series.nunique()),
            'categories': sorted(series.dropna().unique().tolist()),
        }

    return stats


def save_column_stats(stats, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stats, indent=2, allow_nan=False) + '\n')


def column_stats(data_name, num_cols, cat_cols, save_path=None):
    X, y = get_data(data_name)
    stats = get_column_stats(X, y, num_cols=num_cols, cat_cols=cat_cols)

    if save_path is None:
        save_path = Path('exp') / data_name / 'column_stats.json'

    save_column_stats(stats, save_path)
    return stats


def split_data(X, y, dn, is_regression, val_size=0.25, test_size=0.2, random_state=42):
    stratify = None if is_regression else y.to_numpy().ravel()

    X_temp, X_test, y_temp, y_test = train_test_split(
        X, y, test_size=test_size, random_state=random_state, stratify=stratify,
    )
    stratify = None if is_regression else y_temp.to_numpy().ravel()
    X_train, X_val, y_train, y_val = train_test_split(
        X_temp, y_temp, test_size=val_size, random_state=random_state, stratify=stratify,
    )

    splits = {
        'train': pd.concat([X_train, y_train], axis=1),
        'val': pd.concat([X_val, y_val], axis=1),
        'test': pd.concat([X_test, y_test], axis=1),
    }

    out_dir = Path('exp') / dn
    out_dir.mkdir(parents=True, exist_ok=True)

    for split_name, frame in splits.items():
        frame.to_csv(out_dir / f'{split_name}.csv', index=False, header=True)

    return splits


def load_data(dn):
    out_dir = Path('exp') / dn
    return {
        split_name: pd.read_csv(out_dir / f'{split_name}.csv')
        for split_name in ('train', 'val', 'test')
    }


def prepare_data(data_name='default', is_regression=False, **kwargs):
    out_dir = Path('exp') / data_name
    split_files = [out_dir / f'{split}.csv' for split in ('train', 'val', 'test')]

    if all(path.exists() for path in split_files):
        return

    X, y = get_data(data_name, **kwargs)
    return split_data(X, y, dn=data_name, is_regression=is_regression)


if __name__ == "__main__":
    prepare_data()
    config = get_config()
    column_stats("default", config.data.num_cols, config.data.cat_cols)
