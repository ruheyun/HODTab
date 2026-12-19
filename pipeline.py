import pandas as pd
import numpy as np
import torch
import json
import os
from pathlib import Path
from tabcodec import TabCodec, ColumnSpec
from model import TabDiff
from torch.utils.data import DataLoader, TensorDataset
from data import get_data
from absl import flags, app
from ml_collections.config_flags import config_flags
from eval import evaluate

    
FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", 'configs/default.py', "Training configuration.", lock_config=True)


def write_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n')


def main(argv):

    randomSeed = FLAGS.config.seed
    torch.manual_seed(randomSeed)
    torch.cuda.manual_seed(randomSeed)
    torch.cuda.manual_seed_all(randomSeed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(randomSeed)

    device = FLAGS.config.device
    data_name = FLAGS.config.data.dataset
    num_cols = FLAGS.config.data.num_cols
    cat_cols = FLAGS.config.data.cat_cols
    y_col = FLAGS.config.data.y_col
    batch_size = FLAGS.config.training.batch_size
    num_epochs = FLAGS.config.training.epoch
    num_coder = FLAGS.config.training.num_coder
    cat_coder = FLAGS.config.training.cat_coder
    y_coder = FLAGS.config.training.y_coder
    learning_rate = FLAGS.config.optim.lr
    optimizer_type = FLAGS.config.optim.optimizer
    weight_decay = FLAGS.config.optim.weight_decay
    batch_size_sample = FLAGS.config.sampling.batch_size
    timestep_emb_dim = FLAGS.config.diffusion.timestep_emb_dim
    diffusion_total_steps = FLAGS.config.diffusion.num_steps
    diffusion_scheduler = FLAGS.config.diffusion.scheduler

    spec = []
    if num_cols is not None:
        num_spec = [
            ColumnSpec(col, kind="numeric", coder=num_coder)
            for col in num_cols
        ]
        spec += num_spec
    if cat_cols is not None:
        cat_spec = [
            ColumnSpec(col, kind="categorical", coder=cat_coder)
            for col in cat_cols
        ]
        spec += cat_spec
    if y_col is not None:
        y_spec = [
            ColumnSpec(y_col[0], kind="categorical", coder=y_coder)
        ]
        spec += y_spec

    origin_X, origin_y = get_data(data_name=data_name)

    assert (origin_y is not None) == (y_col is not None), "y is error"

    if origin_y is not None:
        flag = True
    else:
        flag = False

    full = pd.concat([origin_X, origin_y], axis=1) if flag else origin_X

    codec = TabCodec(spec, output='frame').fit(full)

    Z = codec.transform(full)

    y_codes = Z[y_col[0]].astype(int).to_numpy().reshape(-1) if flag else None
    Z_feat = Z.drop(columns=[y_col[0]]) if flag else Z


    Z_tensor = torch.tensor(Z_feat.to_numpy(), dtype=torch.float32)
    y_tensor = torch.tensor(y_codes, dtype=torch.long) if flag else None

    n_classes = int(y_codes.max() + 1) if flag else None
    d_in = Z_feat.shape[1]

    dataset = TensorDataset(Z_tensor, y_tensor) if flag else TensorDataset(Z_tensor)

    train_dataloader = DataLoader(dataset=dataset, batch_size=batch_size, shuffle=True)

    diff_model = TabDiff(
        d_in=d_in,
        classes=n_classes,
        timestep_emb_dim=timestep_emb_dim,
        diffusion_total_steps=diffusion_total_steps,
        diffusion_scheduler=diffusion_scheduler,
        device=device,
        num_epochs=num_epochs,
        learning_rate=learning_rate,
        optimizer_type=optimizer_type,
        weight_decay=weight_decay,
        batch_size=batch_size,
        batch_size_sample=batch_size_sample,
        backbone_type=FLAGS.config.model.backbone,
        backbone_config=FLAGS.config.model,
    )

    diff_model.fit(train_dataloader)

    if flag:
        X_gen, y_gen = diff_model.sample(label=y_tensor)
    else:
        X_gen, y_gen = diff_model.sample(n_samples=len(origin_X))

    if isinstance(X_gen, torch.Tensor):
        X_gen = X_gen.cpu().numpy()

    Z_feat_gen = pd.DataFrame(X_gen, columns=Z_feat.columns)
    if flag:
        Z_feat_gen[y_col[0]] = y_gen.cpu().numpy()
    Z_full = Z_feat_gen[Z.columns]

    reverse = codec.inverse_transform(Z_full)   

    out_put = os.path.join('exp', data_name, f'results{randomSeed}.json')

    reverse.to_csv(f'exp/{data_name}/reverse{randomSeed}.csv', index=False, header=True) 
    print(f'Results saved to {out_put}')


if __name__ == '__main__':
    app.run(main)
