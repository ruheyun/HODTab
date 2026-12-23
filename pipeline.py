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
from eval import tstr, evaluate, column_shape
import warnings
warnings.filterwarnings('ignore')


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


def set_seed(randomSeed):
    torch.manual_seed(randomSeed)
    torch.cuda.manual_seed(randomSeed)
    torch.cuda.manual_seed_all(randomSeed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(randomSeed)


def average_nested(list_of_dicts):
    if not list_of_dicts:
        return {}

    keys = set()
    for d in list_of_dicts:
        keys.update(d.keys())

    averaged = {}
    for key in keys:
        values = [d[key] for d in list_of_dicts if key in d and d[key] is not None]
        if not values:
            averaged[key] = None
        elif isinstance(values[0], dict):
            averaged[key] = average_nested(values)
        else:
            averaged[key] = float(np.mean(values))

    return averaged


def generate(cfg, codec, model, ref_df, out_path):
    flag = cfg.data.y_col is not None
    y_name = cfg.data.y_col[0] if flag else None

    ref_encoded = codec.transform(ref_df)

    if flag:
        labels = ref_encoded[y_name].astype(int).to_numpy().reshape(-1)
        x_gen, y_gen = model.sample(label=torch.tensor(labels, dtype=torch.long))
    else:
        x_gen, y_gen = model.sample(n_samples=len(ref_df))

    if isinstance(x_gen, torch.Tensor):
        x_gen = x_gen.cpu().numpy()

    feat_cols = ref_encoded.drop(columns=[y_name]).columns if flag else ref_encoded.columns
    Z_feat_gen = pd.DataFrame(x_gen, columns=feat_cols)
    if flag:
        Z_feat_gen[y_name] = y_gen.cpu().numpy()

    Z_full = Z_feat_gen[ref_encoded.columns]
    reverse = codec.inverse_transform(Z_full)
    reverse = reverse[ref_df.columns]

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    reverse.to_csv(out_path, index=False, header=True)

    return out_path


def main(argv):
    cfg = FLAGS.config

    set_seed(cfg.seed)
    
    data_name = cfg.data.dataset

    spec = build_spec(cfg)

    prepare_data(data_name=data_name, is_regression=cfg.data.is_regression)
    splits = load_data(data_name)

    paths = RunPaths(Path('exp') / data_name)
    
    if cfg.pretraining_enabled:
        public_train_df = pd.read_csv(Path(cfg.data.public_path))
        fit_data = public_train_df
    # elif cfg.generation_enabled:
    #     # generation-only run: reuse the public codec used by pretrain/finetune
    #     public_train_df = pd.read_csv(Path(cfg.data.public_path))
    #     fit_data = public_train_df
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
        stage = cfg.generation.checkpoint
        if stage == 'pretrain':
            checkpoint_dir = paths.pretrain
        elif stage == 'finetune':
            checkpoint_dir = paths.finetune
        else:
            raise ValueError(f"Unknown generation checkpoint: {stage}")

        checkpoint_path = checkpoint_dir / 'checkpoints' / 'checkpoint.pt'
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")

        model = TabDiff.load(checkpoint_dir / 'checkpoints', device=cfg.device)

        for i in range(3):
            out_path = paths.samples(cfg.seed) / f'samples_{stage}_{i}.csv'
            generate(cfg, codec, model, splits['train'], out_path)
        print(f'Samples saved to {paths.samples(cfg.seed)}')

    # ========== evaluate ==========
    if cfg.evaluation_enabled:
        stage = cfg.generation.checkpoint
        run_metrics = []
        run_wd_jsd = []
        run_col_sha = []

        real_features = splits['train'].drop(columns=[cfg.data.y_col[0]])
        metadata = {"columns": {}}
        for col in cfg.data.num_cols:
            metadata["columns"][col] = {"sdtype": "numerical"}
        for col in cfg.data.cat_cols:
            metadata["columns"][col] = {"sdtype": "categorical"}

        for i in range(3):
            sample_path = paths.samples(cfg.seed) / f'samples_{stage}_{i}.csv'
            syn_df = pd.read_csv(sample_path)
            syn_features = syn_df.drop(columns=[cfg.data.y_col[0]])

            result = tstr(syn_df, splits['val'], splits['test'], cfg.data.y_col[0], cfg.data.task_type)
            run_metrics.append(result['metrics'])
            run_wd_jsd.append(evaluate(splits['train'], syn_df, cfg.data.num_cols, cfg.data.cat_cols))
            run_col_sha.append(column_shape(real_features, syn_features, metadata=metadata))

        metrics = average_nested(run_metrics)
        wd_jsd = average_nested(run_wd_jsd)
        col_sha = average_nested(run_col_sha)

        out_path = paths.evaluation(cfg.seed) / 'evaluation.json'
        write_json(out_path, {
            'task': cfg.data.task_type,
            'n_runs': len(run_metrics),
            'metrics': metrics,
            'wd_jsd': wd_jsd,
            'column_shape': col_sha,
        })
        print(f'Evaluation saved to {out_path}')


if __name__ == '__main__':
    app.run(main)

