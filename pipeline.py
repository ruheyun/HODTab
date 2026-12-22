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
from model import TabDiff
from utils import RunPaths


FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", 'configs/default.py', "Training configuration.", lock_config=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def build_spec(cfg):
    spec = []

    if cfg.data.num_cols is not None:
        spec += [
            ColumnSpec(col, kind="numeric", coder=cfg.data.num_coder)
            for col in cfg.data.num_cols
        ]

    if cfg.data.cat_cols is not None:
        spec += [
            ColumnSpec(col, kind="categorical", coder=cfg.data.cat_coder)
            for col in cfg.data.cat_cols
        ]

    if cfg.data.y_col is not None:
        spec += [
            ColumnSpec(cfg.data.y_col[0], kind="categorical", coder=cfg.data.y_coder)
        ]

    return spec


def encode_frame(cfg, codec, df, batch_size):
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
    train_loader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

    return {
        'train_loader': train_loader,
        'd_in': d_in,
        'n_classes': n_classes,
    }


def build_model(cfg, data, stage_cfg, dp_enabled=False):
    return TabDiff(
        d_in=data['d_in'],
        n_classes=data['n_classes'],
        timestep_emb_dim=cfg.diffusion.timestep_emb_dim,
        diffusion_total_steps=cfg.diffusion.num_steps,
        diffusion_scheduler=cfg.diffusion.scheduler,
        device=cfg.device,
        num_epochs=stage_cfg.epoch,
        learning_rate=cfg.optim.lr,
        optimizer_type=cfg.optim.optimizer,
        weight_decay=cfg.optim.weight_decay,
        batch_size=stage_cfg.batch_size,
        batch_size_sample=cfg.sampling.batch_size,
        backbone_type=cfg.model.backbone,
        backbone_config=cfg.model,
        dp_enabled=dp_enabled,
        target_epsilon=cfg.finetuning.epsilon,
        delta=cfg.finetuning.delta,
        max_grad_norm=cfg.finetuning.max_grad_norm,
    )


def main(argv):
    cfg = FLAGS.config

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

    paths = RunPaths(Path('exp') / data_name)
    
    if cfg.pretraining_enabled:
        public_train_df = pd.read_csv(Path(cfg.data.public_path))
        fit_data = public_train_df
    else:
        fit_data = splits['train']

    codec = TabCodec(spec, output='frame').fit(fit_data)

    # ========== pretrain ==========
    if cfg.pretraining_enabled:
        data = encode_frame(cfg, codec, public_train_df, cfg.pretraining.batch_size)

        assert data['n_classes'] == cfg.data.n_classes, "n_classes is error"

        model = build_model(cfg, data, cfg.pretraining)
        
        model.fit(data['train_loader'])

        model.save(paths.pretrain / 'checkpoints', paths.pretrain / 'logs')

    # ========== finetune ==========
    if cfg.finetuning_enabled:
        data = encode_frame(cfg, codec, splits['train'], cfg.finetuning.batch_size)

        assert data['n_classes'] == cfg.data.n_classes, "n_classes is error"

        if cfg.pretraining_enabled:
            model = TabDiff.load(
                paths.pretrain / 'checkpoints',
                device=cfg.device,
                num_epochs=cfg.finetuning.epoch,
                batch_size=cfg.finetuning.batch_size,
                learning_rate=cfg.optim.lr,
                weight_decay=cfg.optim.weight_decay,
                dp_enabled=cfg.dp_enabled,
                target_epsilon=cfg.finetuning.epsilon,
                delta=cfg.finetuning.delta,
                max_grad_norm=cfg.finetuning.max_grad_norm,
            )
        else:
            model = build_model(cfg, data, cfg.finetuning, dp_enabled=cfg.dp_enabled)

        model.fit(data['train_loader'])

        model.save(paths.finetune / 'checkpoints', paths.finetune / 'logs')

    # ========== generate ==========
    if cfg.generation_enabled:
        pass

    # ========== evaluate ==========
    if cfg.evaluation_enabled:
        pass


if __name__ == '__main__':
    app.run(main)

