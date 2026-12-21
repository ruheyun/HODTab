import numpy as np
import pandas as pd
import torch
from tqdm import tqdm
from pathlib import Path
from diffusion import GaussianDiffusion
from backbones import DiffSynthesizer
from torch.optim.lr_scheduler import CosineAnnealingLR
import torch.nn as nn
import torch.optim as optim
from opacus import PrivacyEngine


class TabDiff:
    def __init__(
            self,
            d_in,
            n_classes=None,
            timestep_emb_dim: int = 64,
            diffusion_total_steps: int = 1000,
            diffusion_scheduler: str = 'linear',
            device: str = 'cpu',
            num_epochs: int = 100,
            learning_rate: float = 1e-4,
            optimizer_type: str = 'adamw',
            weight_decay: float = 0,
            batch_size: int = 128,
            batch_size_sample: int | None = None,
            backbone_type: str = 'mlp',
            backbone_config: dict | None = None,
            dp_enabled: bool = False,
            target_epsilon: float = 1.0,
            delta: float = 1e-5,
            max_grad_norm: float = 1.0,
        ):
        self.d_in = d_in
        self.n_classes = n_classes
        self.timestep_emb_dim = timestep_emb_dim
        self.diffusion_total_steps = diffusion_total_steps
        self.diffusion_scheduler = diffusion_scheduler
        self.learning_rate = learning_rate
        self.optimizer_type = optimizer_type
        self.weight_decay = weight_decay
        self.device = device
        self.num_epochs = num_epochs
        self.batch_size = batch_size
        self.batch_size_sample = batch_size_sample
        self.backbone_type = backbone_type
        self.backbone_config = backbone_config
        self.dp_enabled = dp_enabled
        self.max_grad_norm = max_grad_norm
        self.delta = delta
        self.target_epsilon = target_epsilon

        # init the synthesizer model
        self.synthesizer = DiffSynthesizer(
            d_in=d_in,
            n_classes=n_classes,
            time_embed_dim=timestep_emb_dim,
            backbone_type=backbone_type,
            backbone_config=backbone_config,
        )

        # push model to compute device
        self.synthesizer = self.synthesizer.to(self.device)

        # init the diffuser
        self.diffuser = GaussianDiffusion(
            input_dim=d_in,
            denoise_fn=self.synthesizer,
            num_timesteps=diffusion_total_steps,
            scheduler=diffusion_scheduler,
            device=device,
        )

        # init the model optimizer
        if optimizer_type.lower() == 'adamw':
            optimizer_cls = optim.AdamW
        elif optimizer_type.lower() == 'adam':
            optimizer_cls = optim.Adam
        else:
            raise ValueError(f"Unknown optimizer_type: {optimizer_type}")

        self.optimizer = optimizer_cls(
            self.diffuser.parameters(),
            lr=self.learning_rate,
            weight_decay=weight_decay,
        )

        # init the cosine learning rate scheduler
        self.lr_scheduler = CosineAnnealingLR(self.optimizer, T_max=self.num_epochs)

        # placeholder for training history
        self.epoch_loss_history = pd.DataFrame(columns=['epoch', 'loss'])
        self.step_loss_history = pd.DataFrame(columns=['step', 'loss'])


    def fit(self, train_dataloader):
        """ Fit function for training the Diff model

        Args:
            train_dataloader (DataLoader): PyTorch DataLoader containing training data
        """

        if self.dp_enabled:
            train_dataloader = self._setup_dp(train_dataloader)

        # init the training progress bar
        pbar = tqdm(iterable=range(self.num_epochs), position=0, leave=True)

        # iterate over training epochs
        for epoch in pbar:

            loss = self.train_epoch(
                dataloader=train_dataloader,
                optimizer=self.optimizer,
                scheduler=self.lr_scheduler,
            )
                
            # determine mean training round loss
            pbar.set_description(f"Epoch {epoch + 1:04d} | Train Loss: {loss:.6f}")

            # save training history
            self.epoch_loss_history.loc[len(self.epoch_loss_history)] = {'epoch': epoch + 1, 'loss': loss}

        if self.dp_enabled:
            self.epsilon = self.privacy_engine.get_epsilon(delta=self.delta)

    def _setup_dp(self, train_dataloader):
        privacy_engine = PrivacyEngine()

        self.diffuser, self.optimizer, train_dataloader = privacy_engine.make_private_with_epsilon(
            module=self.diffuser,
            optimizer=self.optimizer,
            data_loader=train_dataloader,
            epochs=self.num_epochs,
            target_epsilon=self.target_epsilon,
            target_delta=self.delta,
            max_grad_norm=self.max_grad_norm,
        )

        self.diffuser.compute_loss = self.diffusion._module.compute_loss
        # the scheduler must track the wrapped optimizer
        self.lr_scheduler = CosineAnnealingLR(self.optimizer, T_max=self.num_epochs)
        self.privacy_engine = privacy_engine

        return train_dataloader

    def train_epoch(
            self,
            dataloader,
            optimizer,
            scheduler,
        ):
        """Training module for single epoch, update model parameters and return losses

        Args:
            dataloader (DataLoader): torch Dataloader
            optimizer (Optimizer): optimizer
            scheduler (LRScheduler): learning rate scheduler

        Returns:
            float: mean loss for the epoch
        """
        total_losses = []

        # iterate over distinct mini-batches
        for batch in dataloader:
            # set network in training mode
            self.synthesizer.train()

            if isinstance(batch, torch.Tensor):
                x = batch
                y = None
            elif isinstance(batch, (list, tuple)):
                x = batch[0]
                y = batch[1] if len(batch) > 1 else None
            else:
                raise ValueError("Batch must be a torch.Tensor or a tuple/list of tensors.")    
            
            # push batch to compute device
            x = x.to(self.device)
            if y is not None:
                y = y.long().to(self.device)

            # reset encoder and decoder gradients
            optimizer.zero_grad(set_to_none=True)

            # run error back-propagation
            loss = self.diffuser.compute_loss(x, y)
            loss.backward()

            # optimize encoder and decoder parameters
            optimizer.step()

            # collect rec error losses
            total_losses.append(loss.detach().cpu().numpy())

            self.step_loss_history.loc[len(self.step_loss_history)] = {'step': len(self.step_loss_history) + 1, 'loss': loss.detach().cpu().numpy()}

        # average of rec errors
        total_losses_mean = np.mean(np.array(total_losses))

        # update learning rate according to the scheduler
        scheduler.step()

        return total_losses_mean

    @torch.no_grad()
    def sample(self, n_samples:int | None=None, label: torch.Tensor | None=None):
        """ Generation of samples. 
            For unconditional sampling use n_samples, for conditional sampling provide label.

        Args:
            n_samples (int, optional): number of samples to sample. Defaults to None.
            label (tensor, optional): list of labels for conditional sampling. Defaults to None.

        Raises:
            Exception: If neither n_samples nor label is provided.

        Returns:
            pd.DataFrame: decoded sample dataframe
        """

        if (n_samples is None) and (label is None):
            raise Exception("either n_samples or label needs to be given")

        if label is not None:
            label = torch.as_tensor(label, dtype=torch.long, device=self.device).reshape(-1)
            n_samples = len(label)

        x_gen, y_gen = self.diffuser.sample_all(n_samples, self.batch_size_sample, y_conditions=label)

        return x_gen, y_gen
    
    def save(self, checkpoint_path, log_path):
        checkpoint_path = Path(checkpoint_path)
        log_path = Path(log_path)
        checkpoint_path.mkdir(parents=True, exist_ok=True)
        log_path.mkdir(parents=True, exist_ok=True)

        if self.backbone_config is None:
            backbone_config = None
        elif hasattr(self.backbone_config, 'to_dict'):
            backbone_config = self.backbone_config.to_dict()
        else:
            backbone_config = dict(self.backbone_config)

        checkpoint = {
            'model_state_dict': self.diffuser._denoise_fn.state_dict(),
            'model_params': {
                'd_in': self.d_in,
                'n_classes': self.n_classes,
                'time_embed_dim': self.timestep_emb_dim,
                'backbone_type': self.backbone_type,
                'backbone_config': backbone_config,
                'batch_size_sample': self.batch_size_sample,
            },
            'diffusion_params': {
                'num_timesteps': self.diffusion_total_steps,
                'scheduler': self.diffusion_scheduler,
            },
            'train_params': {
                'epochs': self.num_epochs,
                'lr': self.learning_rate,
                'optimizer_type': self.optimizer_type,
                'weight_decay': self.weight_decay,
                'batch_size': self.batch_size,
                'dp_enabled': self.dp_enabled,
                'target_epsilon': self.target_epsilon,
                'delta': self.delta,
                'max_grad_norm': self.max_grad_norm,
            },
        }

        torch.save(checkpoint, checkpoint_path / 'checkpoint.pt')

        self.epoch_loss_history.to_csv(log_path / 'epoch_loss.csv', index=False)
        self.step_loss_history.to_csv(log_path / 'step_loss.csv', index=False)

    @classmethod
    def load(cls, checkpoint_path, device=None, **overrides):
        checkpoint_path = Path(checkpoint_path)
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / 'checkpoint.pt'

        device = device or 'cpu'
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=True)

        model_params = checkpoint['model_params']
        diffusion_params = checkpoint['diffusion_params']
        train_params = checkpoint['train_params']

        kwargs = {
            'd_in': model_params['d_in'],
            'n_classes': model_params['n_classes'],
            'timestep_emb_dim': model_params.get('time_embed_dim', 64),
            'diffusion_total_steps': diffusion_params['num_timesteps'],
            'diffusion_scheduler': diffusion_params['scheduler'],
            'device': device,
            'num_epochs': train_params.get('epochs', 100),
            'learning_rate': train_params.get('lr', 1e-4),
            'optimizer_type': train_params.get('optimizer_type', 'adamw'),
            'weight_decay': train_params.get('weight_decay', 0),
            'batch_size': train_params.get('batch_size', 128),
            'batch_size_sample': model_params.get('batch_size_sample'),
            'backbone_type': model_params['backbone_type'],
            'backbone_config': model_params.get('backbone_config'),
            'dp_enabled': train_params.get('dp_enabled', False),
            'target_epsilon': train_params.get('target_epsilon', 1.0),
            'delta': train_params.get('delta', 1e-5),
            'max_grad_norm': train_params.get('max_grad_norm', 1.0),
        }
        kwargs.update(overrides)

        model = cls(**kwargs)
        model.diffuser._denoise_fn.load_state_dict(checkpoint['model_state_dict'])
        return model

