#python3

from typing import NamedTuple

class Config():
    vocab_size: int 
    context_length: int
    emb_dim: int
    num_heads: int
    num_layers: int
    dropout_rate: float
    qkv_bias: bool

    def __init__(self, vocab_size: int, context_length: int, emb_dim: int, num_heads: int, num_layers: int, dropout_rate: float, use_qkv_bias: bool):
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.use_qkv_bias = use_qkv_bias


GPT_CONFIG_124M = Config(
    vocab_size= 50257,     
    context_length= 1024,  
    emb_dim= 768,         
    num_heads= 12,         
    num_layers= 12,         
    dropout_rate= 0.1,       
    use_qkv_bias= False       
)

GPT_CONFIG_124M_SMALL_CONTEXT = Config(
    vocab_size= 50257,     
    context_length= 256,  
    emb_dim= 768,         
    num_heads= 12,         
    num_layers= 12,         
    dropout_rate= 0.1,       
    use_qkv_bias= False       
)
