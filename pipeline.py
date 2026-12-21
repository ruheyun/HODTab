import json
import numpy as np
import pandas as pd
import torch
from pathlib import Path
from tabcodec import TabCodec, ColumnSpec
from torch.utils.data import DataLoader, TensorDataset
from data import prepare_data, load_data
from absl import flags, app
from ml_collections.config_flags import config_flags


FLAGS = flags.FLAGS
flags.DEFINE_string('mode', 'pretrain', 'Which stage to run: pretrain or finetune.')
config_flags.DEFINE_config_file("config", 'configs/default.py', "Training configuration.", lock_config=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def build_spec(cfg):
    spec = []

    if cfg.data.num_cols is not None:
        spec += [
            ColumnSpec(col, kind="numeric", coder=cfg.training.num_coder)
            for col in cfg.data.num_cols
        ]

    if cfg.data.cat_cols is not None:
        spec += [
            ColumnSpec(col, kind="categorical", coder=cfg.training.cat_coder)
            for col in cfg.data.cat_cols
        ]

    if cfg.data.y_col is not None:
        spec += [
            ColumnSpec(cfg.data.y_col[0], kind="categorical", coder=cfg.training.y_coder)
        ]

    return spec


def encode_frame(cfg, codec, df):
    flag = cfg.data.y_col is not None
    y_name = cfg.data.y_col[0] if flag else None

    Z = codec.transform(df)

    y_codes = Z[y_name].astype(int).to_numpy().reshape(-1) if flag else None
    Z_feat = Z.drop(columns=[y_name]) if flag else Z

    Z_tensor = torch.tensor(Z_feat.to_numpy(), dtype=torch.float32)
    y_tensor = torch.tensor(y_codes, dtype=torch.long) if flag else None

    n_classes = int(y_codes.max() + 1) if flag else None
    d_in = Z_feat.shape[1]

    dataset = TensorDataset(Z_tensor, y_tensor) if flag else TensorDataset(Z_tensor)
    train_loader = DataLoader(dataset=dataset, batch_size=cfg.training.batch_size, shuffle=True)

    return {
        'train_loader': train_loader,
        'd_in': d_in,
        'n_classes': n_classes,
    }


def get_target_df(cfg, public_train_df):
    private_path = getattr(cfg.data, 'private_path', None)
    if private_path is None:
        # TODO: replace with the private data loader once it is available
        return public_train_df
    return pd.read_csv(private_path)


def main(argv):
    cfg = FLAGS.config
    mode = FLAGS.mode

    randomSeed = cfg.seed
    torch.manual_seed(randomSeed)
    torch.cuda.manual_seed(randomSeed)
    torch.cuda.manual_seed_all(randomSeed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(randomSeed)

    data_name = cfg.data.dataset

    spec = build_spec(cfg)

    prepare_data(data_name=data_name, is_regression=cfg.data.is_regression)
    splits = load_data(data_name)
    public_train_df = splits['train']

    # The codec is always fit on the public training data.
    codec = TabCodec(spec, output='frame').fit(public_train_df)

    if mode == 'pretrain':
        target_df = public_train_df
    elif mode == 'finetune':
        target_df = get_target_df(cfg, public_train_df)
    else:
        raise ValueError(f'Unknown mode: {mode}')

    data = encode_frame(cfg, codec, target_df)

    if mode == 'pretrain' and cfg.data.y_col is not None:
        assert data['n_classes'] == cfg.data.n_classes, "n_classes is error"

    if mode == 'pretrain':
        from pretrain import pretrain
        pretrain(data, cfg)
    else:
        from finetune import finetune
        finetune(data, cfg)


if __name__ == '__main__':
    app.run(main)
