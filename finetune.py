from pathlib import Path
from model import TabDiff


def finetune(data, cfg):
    pretrain_dir = Path('exp') / cfg.data.dataset / 'pretrain'

    model = TabDiff.load(
        pretrain_dir / 'checkpoints',
        device=cfg.device,
        num_epochs=cfg.training.epoch,
        learning_rate=cfg.optim.lr,
        weight_decay=cfg.optim.weight_decay,
    )

    # TODO: wrap the optimizer with Opacus PrivacyEngine for DP fine-tuning
    model.fit(data['train_loader'])

    run_dir = Path('exp') / cfg.data.dataset / 'finetune'
    model.save(run_dir / 'checkpoints', run_dir / 'logs')
