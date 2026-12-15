from configs.base_config import get_base_config


def get_config():
    config = get_base_config()
    config.seed = 2026

    config.training.epoch = 100
    config.model.cross_num_layers = 0

    config.data.dataset = "xor"
    config.data.rho = 0.6

    config.data.num_cols = None
    config.data.cat_cols = [
        "X1",
        "X2",
        "X3",
    ]
    config.data.y_col = None

    return config
