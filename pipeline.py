import pandas as pd
import numpy as np
import torch
import json
import os
from pathlib import Path
from tabcodec import TabCodec
from model import TabDiff
from torch.utils.data import DataLoader, TensorDataset
from data import get_data
from absl import flags, app
from ml_collections.config_flags import config_flags
from eval import evaluate

    
FLAGS = flags.FLAGS
config_flags.DEFINE_config_file("config", 'configs/xor.py', "Training configuration.", lock_config=True)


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

    data_name = FLAGS.config.data.dataset
    rho = FLAGS.config.data.rho
    spec = FLAGS.config.data.spec

    origin_X, origin_y = get_data(data_name=data_name, rho=rho)
    full = pd.concat([origin_X, origin_y], axis=1)

    codec = TabCodec(spec, output='frame').fit(full)

    Z = codec.transform(full)

    label_col = 'Label'
    y_codes = Z[label_col].astype(int).to_numpy().reshape(-1)
    Z_feat = Z.drop(columns=[label_col], axis=1)

    Z_tensor = torch.tensor(Z_feat.to_numpy(), dtype=torch.float32)
    y_tensor = torch.tensor(y_codes, dtype=torch.long)

    n_classes = int(y_codes.max() + 1)
    d_in = Z_feat.shape[1]
    dataset = TensorDataset(Z_tensor, y_tensor)

    train_dataloader = DataLoader(dataset=dataset, batch_size=256, shuffle=True)

    diff_model = TabDiff(
        d_in=d_in,
        classes=n_classes,
        batch_size=256,
        batch_size_sample=1000,
        device= 'cuda',
    )

    diff_model.fit(train_dataloader)

    X_gen, y_gen = diff_model.sample(n_samples=len(origin_X))

    if isinstance(X_gen, torch.Tensor):
        X_gen = X_gen.cpu().numpy()

    Z_feat_gen = pd.DataFrame(X_gen, columns=Z_feat.columns)
    Z_feat_gen[label_col] = y_gen.cpu().numpy()
    Z_full = Z_feat_gen[Z.columns]

    reverse = codec.inverse_transform(Z_full)   

    out_put = os.path.join('exp', data_name, str(rho), f'results{randomSeed}.json')


    result = evaluate(reverse, rho)

    write_json(out_put, {
        **result,
    })

    reverse.to_csv(f'exp/{data_name}/{str(rho)}/reverse{randomSeed}.csv', index=False, header=True) 
    print(f'Results saved to {out_put}')


if __name__ == '__main__':
    app.run(main)
