#python3

import torch
import torch.nn as nn

from config import Config

from layers.Layers import TransformerBlock, LayerNorm

class GPTModel(nn.Module):

    def __init__(self, config: Config) -> None:
        super().__init__()
        self.token_embedding = nn.Embedding(config.vocab_size, config.emb_dim)
        self.position_embedding = nn.Embedding(config.context_length, config.emb_dim)
        self.embedding_dropout = nn.Dropout(config.dropout_rate)

        self.transformer_blocks = nn.Sequential(
            *[TransformerBlock(config) for _ in range(config.num_layers)]
        )

        self.final_norm = LayerNorm(config.emb_dim)

        self.output_layer = nn.Linear(config.emb_dim, config.vocab_size, bias=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        _, num_tokens = x.shape

        token_embeddings = self.token_embedding(x)
        position_embeddings = self.position_embedding(torch.arange(num_tokens, device=x.device))

        x = token_embeddings + position_embeddings

        x = self.embedding_dropout(x)

        x = self.transformer_blocks(x)
        x = self.final_norm(x)

        x = self.output_layer(x)

        return x

def generate_text(
    model: GPTModel, 
    input: torch.Tensor, 
    max_new_tokens: int, 
    context_size:int
)-> torch.Tensor:
    for _ in range(max_new_tokens):
        input_cond = input[:, -context_size:]
        with torch.no_grad():
            logits = model(input_cond)

        logits = logits[:, -1, :]
        probas = torch.softmax(logits, dim=-1)
        next_input = torch.argmax(probas, dim=-1, keepdim=True)
        input = torch.cat((input, next_input), dim=1)

    return input

def generate(
    model: GPTModel,
    input: torch.Tensor,
    max_new_tokens: int,
    context_size: int,
    top_k: int | None = None,
    temperature: float = 1.0,
    end_of_sentence_token: int | None = None,
) -> torch.Tensor:
    for _ in range(max_new_tokens):
        input_cond = input[:, -context_size:]

        with torch.no_grad():
            logits = model(input_cond)
        logits = logits[:, -1, :]

        if top_k is not None:                
            top_logits, _ = torch.topk(logits, top_k)
            min_val = top_logits[:, -1]
            logits = torch.where(
                logits < min_val,
                torch.tensor(float('-inf')).to(logits.device),
                logits
            )

        if temperature == 0.0:
            next_input = torch.argmax(logits, dim=-1, keepdim=True)
        else:
            logits = logits / temperature
            probas = torch.softmax(logits, dim=-1)
            next_input = torch.multinomial(probas, num_samples=1)

        if end_of_sentence_token is not None and next_input == end_of_sentence_token:
            break

        input = torch.cat((input, next_input), dim=1)
    return input
