from pathlib import Path
from model import TabDiff


def pretrain(data, cfg):
    model = TabDiff(
        d_in=data['d_in'],
        n_classes=data['n_classes'],
        timestep_emb_dim=cfg.diffusion.timestep_emb_dim,
        diffusion_total_steps=cfg.diffusion.num_steps,
        diffusion_scheduler=cfg.diffusion.scheduler,
        device=cfg.device,
        num_epochs=cfg.training.epoch,
        learning_rate=cfg.optim.lr,
        optimizer_type=cfg.optim.optimizer,
        weight_decay=cfg.optim.weight_decay,
        batch_size=cfg.training.batch_size,
        batch_size_sample=cfg.sampling.batch_size,
        backbone_type=cfg.model.backbone,
        backbone_config=cfg.model,
    )

    model.fit(data['train_loader'])

    run_dir = Path('exp') / cfg.data.dataset / 'pretrain'
    model.save(run_dir / 'checkpoints', run_dir / 'logs')
