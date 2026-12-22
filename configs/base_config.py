import ml_collections
import torch


def get_base_config():
    config = ml_collections.ConfigDict()
    config.seed = 2026
    config.device = torch.device('cuda:0') if torch.cuda.is_available() else torch.device('cpu')
    config.pretraining_enabled = False
    config.finetuning_enabled = False
    config.generation_enabled = False
    config.evaluation_enabled = True
    config.dp_enabled = True

    # data
    config.data = data = ml_collections.ConfigDict()
    data.is_regression = False
    data.num_coder = 'minmax'
    data.cat_coder = 'catconverter'
    data.y_coder = 'ordinal'

    # model
    config.model = model = ml_collections.ConfigDict()
    model.backbone = 'mlp'
    
    # optimization
    config.optim = optim = ml_collections.ConfigDict()
    optim.weight_decay = 0
    optim.optimizer = 'AdamW'
    optim.lr = 1e-4

    # diffusion
    config.diffusion = diffusion = ml_collections.ConfigDict()
    diffusion.num_steps = 1000
    diffusion.scheduler = 'linear'
    diffusion.timestep_emb_dim = 64
    
    # pretraining
    config.pretraining = pretraining = ml_collections.ConfigDict()
    pretraining.batch_size = 1000
    pretraining.epoch = 300

    # finetuning
    config.finetuning = finetuning = ml_collections.ConfigDict()
    finetuning.batch_size = 512
    finetuning.epoch = 20
    finetuning.epsilon = 1.0
    finetuning.delta = 1e-5
    finetuning.max_grad_norm = 1.0
    
    # sampling
    config.sampling = sampling = ml_collections.ConfigDict()
    sampling.batch_size = 1000

    # generation
    config.generation = generation = ml_collections.ConfigDict()
    generation.checkpoint = 'finetune'

    # evaluation
    config.eval = evaluate = ml_collections.ConfigDict()

    # test
    config.test = test = ml_collections.ConfigDict()

    return config

