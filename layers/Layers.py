#python3

import torch
import torch.nn as nn

from config import Config
from attention.MultiHeadAttention import MultiHeadAttention

class LayerNorm(nn.Module):

    def __init__(self, emb_dim: int) -> None:
        super().__init__()
        self.emb_dim = emb_dim
        self.eps = 1e-5

        self.scale = nn.Parameter(torch.ones(emb_dim))
        self.shift = nn.Parameter(torch.zeros(emb_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        mean = torch.mean(x, dim=-1, keepdim=True)
        var = torch.var(x, dim=-1, keepdim=True, unbiased=False)
        normealized_x = (x - mean) * torch.rsqrt(var + self.eps)
        return self.scale * normealized_x + self.shift

class GELU(nn.Module):

    def __init__(self) -> None:
        super().__init__()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return 0.5 * x * (1 + torch.tanh(torch.sqrt(torch.tensor(2 / torch.pi)) * (x + 0.044715 * torch.pow(x, 3))))

class FeedForward(nn.Module):

    def __init__(self, config: Config) -> None:
        self.layers = nn.Sequential(
            nn.Linear(config.emb_dim, 4 * config.emb_dim),
            GELU(),
            nn.Linear(4 * config.emb_dim, config.emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.layers(x)
    
class TransformerBlock(nn.Module):
    layer_norm1: LayerNorm
    layer_norm2: LayerNorm
    attention: MultiHeadAttention
    feed_forward: FeedForward
    dropout: nn.Dropout

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.config = config

        self.attention = MultiHeadAttention(
            d_in=config.emb_dim,
            d_out=config.emb_dim,
            context_length=config.context_length,
            num_heads=config.num_heads,
            dropout_rate=config.dropout_rate,
            use_bias=config.use_qkv_bias
            
        )

        self.layer_norm1 = LayerNorm(config.emb_dim)
        self.layer_norm2 = LayerNorm(config.emb_dim)

        self.feed_forward = FeedForward(config)

        self.dropout = nn.Dropout(config.dropout_rate)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        shortcut = x
        y = self.layer_norm1(x)
        y = self.attention(y)
        y = self.dropout(y)
        y = y + shortcut

        shortcut = y
        y = self.layer_norm2(y)
        y = self.feed_forward(y)
        y = self.dropout(y)
        y = y + shortcut

        return y
