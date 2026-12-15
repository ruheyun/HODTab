import torch
import torch.nn as nn
import math


class SinusoidalPositionEmbeddings(nn.Module):
    """
    Standard sinusoidal time embedding module.
    
    Args:
        dim (int): The dimension of the sinusoidal embeddings. Must be even.
    """
    def __init__(self, dim):
        super().__init__()
        assert dim % 2 == 0, "Sinusoidal dimension must be even"
        self.dim = dim

    def forward(self, time):
        """
        Forward pass for sinusoidal position embeddings.
        
        Args:
            time (torch.Tensor): Timesteps of shape [batch_size].
            
        Returns:
            torch.Tensor: Sinusoidal embeddings of shape [batch_size, dim].
        """
        # time shape: [batch_size]
        device = time.device
        half_dim = self.dim // 2
        embeddings = math.log(10000) / (half_dim - 1)
        embeddings = torch.exp(torch.arange(half_dim, device=device) * -embeddings)
        embeddings = time[:, None] * embeddings[None, :]
        embeddings = torch.cat((embeddings.sin(), embeddings.cos()), dim=-1)
        # embeddings shape: [batch_size, dim]
        return embeddings


class CrossNetwork(nn.Module):
    """
    Cross Network for feature interactions.
    
    Args:
        dim (int): The dimension of the input features.
        num_layers (int): Number of cross layers.
    """
    def __init__(self, dim, num_layers=3):
        super().__init__()
        self.num_layers = num_layers
        self.layers = nn.ModuleList([
            nn.Linear(dim, dim) for _ in range(num_layers)
        ])

    def forward(self, x):
        x0 = x
        for layer in self.layers:
            x = x0 * layer(x) + x

        return x


class ResidualBlock(nn.Module):
    """A simple residual block for the MLP."""
    def __init__(self, hidden_dim):
        super().__init__()
        self.layer1 = nn.Linear(hidden_dim, hidden_dim)
        self.layer2 = nn.Linear(hidden_dim, hidden_dim)
        self.activation = nn.SiLU()

    def forward(self, x):
        identity = x
        out = self.activation(self.layer1(x))
        out = self.layer2(out)
        return identity + out
    

class MLPBackbone(nn.Module):
    """
    MLP Backbone.
    
    Args:
        num_features (int): The dimension of the input tabular features.
        out_features (int): The dimension of the output tabular features.
        hidden_dim (int, optional): Hidden layer dimension. Defaults to 256.
        num_blocks (int, optional): Number of residual blocks. Defaults to 4.
    """
    def __init__(self, num_features, out_features, hidden_dim=256, num_blocks=4, cross_num_layers=0):
        super().__init__()
        self.cross_num_layers = cross_num_layers
        
        # Input projection now takes features + condition embedding
        self.input_proj = nn.Linear(num_features, hidden_dim)
        
        self.blocks = nn.ModuleList([
            ResidualBlock(hidden_dim) for _ in range(num_blocks)
        ])

        #
        self.cross_net = (
            CrossNetwork(num_features, cross_num_layers)
            if cross_num_layers > 0 else None
        )

        out_dim = hidden_dim + (num_features if cross_num_layers > 0 else 0)
        
        self.output_proj = nn.Linear(out_dim, out_features)

    def forward(self, x):
        # x shape: [batch_size, num_features]
        
        h = self.input_proj(x)

        for block in self.blocks:
            h = block(h)

        if self.cross_net is not None:
            h_cross = self.cross_net(x)
            h = torch.cat([h, h_cross], dim=-1)

        return self.output_proj(h)


class TransformerBackbone(nn.Module):
    """
    Transformer Backbone.
    
    Args:
        num_features (int): The dimension of the input tabular features.
        d_model (int, optional): The dimension of the transformer model. Defaults to 256.
        n_head (int, optional): Number of attention heads. Defaults to 8.
        num_layers (int, optional): Number of transformer encoder layers. Defaults to 6.
        dim_feedforward (int, optional): Dimension of the feedforward network model. Defaults to 1024.
    """
    def __init__(self, num_features, out_features, d_model=256, n_head=8, num_layers=6, dim_feedforward=1024):
        super().__init__()
        self.num_features = num_features
        self.out_features = out_features
        self.d_model = d_model
        self.dim_feedforward = dim_feedforward
        
        self.feature_embed = nn.Linear(1, d_model)
        self.pos_embed = nn.Embedding(num_features, d_model)
        
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=n_head, dim_feedforward=dim_feedforward,
            dropout=0.1, batch_first=True
        )
        self.transformer_encoder = nn.TransformerEncoder(encoder_layer, num_layers=num_layers)
        
        self.token_proj = nn.Linear(d_model, 1)
        self.output_proj = nn.Linear(num_features, out_features)

    def forward(self, x):
        # x shape: [batch_size, num_features]
                
        # Reshape and embed features
        x_emb = self.feature_embed(x.unsqueeze(-1)) # [batch_size, num_features, d_model]
        x_emb = x_emb + self.pos_embed.weight.unsqueeze(0)  # Add positional embedding
        h = self.transformer_encoder(x_emb)  # [batch_size, num_features, d_model]
        h = self.token_proj(h).squeeze(-1)  # [batch_size, num_features]
        
        return self.output_proj(h)  # [batch_size, out_features]


class UNetBackbone(nn.Module):
    """
    U-Net backbone.
    - Conditioning added as per-layer linear projection and summed pre-activation.
    
    Args:
        num_features (int): The dimension of the input tabular features.
        cond_dim (int): The dimension of the conditioning embedding.
        hidden_dims (list of int, optional): Dimensions of the hidden layers. Defaults to [256, 512].
        activation (callable, optional): Activation function to use. Defaults to nn.SiLU.
    """
    def __init__(self, num_features, out_features, hidden_dims=[256, 512], activation=nn.SiLU):
        super().__init__()
        self.num_features = num_features
        self.out_features = out_features
        self.hidden_dims = list(hidden_dims)
        self.activation = activation()

        # --- Encoder (Down Path) ---
        self.down_blocks = nn.ModuleList()

        # in/out dims for down path: [num_features -> h0, h0 -> h1, ...]
        in_dim = num_features
        for hdim in self.hidden_dims:
            self.down_blocks.append(nn.Linear(in_dim, hdim))
            in_dim = hdim

        # --- Bottleneck ---
        bot_dim = self.hidden_dims[-1] if self.hidden_dims else num_features
        self.bottleneck = nn.Linear(bot_dim, bot_dim)

        # --- Decoder (Up Path) ---
        # Build sequentially so in_dim matches the runtime concatenation (h + skip)
        self.up_blocks = nn.ModuleList()
        h_dim = bot_dim
        for i in reversed(range(len(self.hidden_dims))):
            skip_dim = self.hidden_dims[i]
            out_dim = self.hidden_dims[i-1] if i > 0 else num_features
            in_dim = h_dim + skip_dim
            self.up_blocks.append(nn.Linear(in_dim, out_dim))
            h_dim = out_dim  # will be input 'h' width for the next up block

        self.output_proj = nn.Linear(num_features, out_features)

    def forward(self, x):
        """
        Forward pass for the U-Net backbone.
        
        Args:
            x (torch.Tensor): Input noisy data of shape [batch_size, num_features].
            
        Returns:
            torch.Tensor: Denoised data (or noise prediction) of shape [batch_size, num_features].
        """
        skips = []
        h = x

        # --- Down Path ---
        for block in self.down_blocks:
            h = self.activation(block(h))  # [B, out_dim]
            skips.append(h)                    # store activated output

        # --- Bottleneck ---
        h = self.activation(self.bottleneck(h))

        # --- Up Path ---
        for block in self.up_blocks:
            skip = skips.pop()                 # matches decoder depth
            h = torch.cat([h, skip], dim=1)    # [B, in_dim]
            h = self.activation(block(h))  # [B, out_dim]

        return self.output_proj(h)


class DiffSynthesizer(nn.Module):
    """
    A conditional diffusion model for tabular data with swappable backbones.
    """
    def __init__(
            self, 
            d_in: int, 
            n_classes: int | None = None, 
            time_embed_dim: int | None = None,
            backbone_type: str = 'mlp',            
            backbone_config: dict | None = None,
        ):
        super().__init__()

        if backbone_config is None:
            backbone_config = {}

        if time_embed_dim is None:
            time_embed_dim = 64

        self.proj = nn.Linear(d_in, time_embed_dim)

        # --- 1. Conditioning Embeddings ---
        self.time_embed_mlp = nn.Sequential(
            SinusoidalPositionEmbeddings(time_embed_dim),
            nn.Linear(time_embed_dim, time_embed_dim),
            nn.SiLU()
        )

        if n_classes is not None:
            self.label_embed = nn.Embedding(n_classes, time_embed_dim)
                
        # --- 2. Backbone Switch ---        
        if backbone_type == 'mlp':
            self.backbone = MLPBackbone(
                num_features=time_embed_dim,
                out_features=d_in,
                hidden_dim=backbone_config.get('mlp_hidden_dim', 128),
                num_blocks=backbone_config.get('mlp_num_residual_blocks', 2),
                cross_num_layers=backbone_config.get('cross_num_layers', 0),
            )
        elif backbone_type == 'transformer':
            self.backbone = TransformerBackbone(
                num_features=time_embed_dim,
                out_features=d_in,
                d_model=backbone_config.get('d_model', 1024),
                n_head=backbone_config.get('transformer_n_head', 2),
                num_layers=backbone_config.get('transformer_num_layers', 2),
                dim_feedforward=backbone_config.get('transformer_dim_feedforward', 4096)
            )
        elif backbone_type == 'unet':
            self.backbone = UNetBackbone(
                num_features=time_embed_dim,
                out_features=d_in,
                hidden_dims=backbone_config.get('unet_hidden_dims', [256, 512])
            )
        else:
            raise ValueError(f"Unknown backbone_type: {backbone_type}")         
    
    def forward(self, x, timesteps, y=None):
        # --- 1. Compute Conditioning Embedding ---
        # [batch_size, cond_embed_dim]
        t_emb = self.time_embed_mlp(timesteps)
        
        # [batch_size, cond_embed_dim]
        if y is not None:
            assert hasattr(self, 'label_embed'), "Label embedding is not defined but y is provided."
            # Combine embeddings
            cond_emb = t_emb + self.label_embed(y)
        else:
            cond_emb = t_emb 

        # --- 2. Pass to Backbone ---
        # The backbone predicts the noise
        x = self.proj(x) + cond_emb

        return self.backbone(x)
