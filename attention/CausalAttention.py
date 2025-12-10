#python3

import torch
import torch.nn as nn

class CausalAttention(nn.Module):
    mask: torch.Tensor

    def __init__(self, d_in: int, d_out: int, context_length: int, dropout_rate: float, use_bias=False) -> None:
        super().__init__()
        self.W_query = nn.Linear(d_in, d_out, bias=use_bias)
        self.W_key = nn.Linear(d_in, d_out, bias=use_bias)
        self.W_value = nn.Linear(d_in, d_out, bias=use_bias)
        self.dropout = nn.Dropout(dropout_rate)

        self.register_buffer(
            'mask', 
            torch.triu(torch.ones(context_length, context_length), diagonal=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        batch_size, num_tokens, d_in = x.shape 

        queries = self.W_query(x)
        keys = self.W_key(x)
        values = self.W_value(x)

        attention_scores = queries @ keys.transpose(1, 2)
        attention_scores.masked_fill_(self.mask.bool()[:num_tokens, :num_tokens], -torch.inf)
        attention_weights = torch.softmax(attention_scores / d_in ** 0.5, dim=-1)
        attention_weights = self.dropout(attention_weights)

        return attention_weights @ values
