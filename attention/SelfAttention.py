#pytohn3

import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    W_query: nn.Linear
    W_key: nn.Linear
    W_value: nn.Linear

    def __init__(self, d_in: int, d_out: int, use_bias=False) -> None:
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=use_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=use_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=use_bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attention_scores = queries @ keys.T

        attention_weights = torch.softmax(attention_scores / keys.shape[-1] ** 0.5, dim=-1)
        attention = attention_weights @ values

        return attention
