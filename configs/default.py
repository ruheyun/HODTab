from configs.base_config import get_base_config


def get_config():
    config = get_base_config()

    config.pretraining.epoch = 300
    config.finetuning.epoch = 300

    config.data.dataset = "default"
    config.data.public_path = 'llm_data/default.csv'
    config.data.is_regression = False
    config.data.task_type = 'binary'  # multiclass regression
    config.data.n_classes = 2
    config.data.num_cols = [
        "LIMIT_BAL",
        "BILL_AMT1",
        "BILL_AMT2",
        "BILL_AMT3",
        "BILL_AMT4",
        "BILL_AMT5",
        "BILL_AMT6",
        "PAY_AMT1",
        "PAY_AMT2",
        "PAY_AMT3",
        "PAY_AMT4",
        "PAY_AMT5",
        "PAY_AMT6",
    ]
    config.data.cat_cols = [
        "SEX",
        "EDUCATION",
        "MARRIAGE",
        "AGE",
        "PAY_0",
        "PAY_2",
        "PAY_3",
        "PAY_4",
        "PAY_5",
        "PAY_6",
    ]
    config.data.y_col = [
        "Label",
    ]

    return config
