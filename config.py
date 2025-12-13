#python3

from typing import NamedTuple

class OverrideConfig():
    def __init__(
        self,
        emb_dim: int | None = None,
        n_layers: int | None = None,
        n_heads: int | None = None,
        context_length: int | None = None,
        use_qkv_bias: bool | None = None,
    ):
        self.emb_dim = emb_dim
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.context_length = context_length
        self.use_qkv_bias = use_qkv_bias


class Config():
    vocab_size: int 
    context_length: int
    emb_dim: int
    num_heads: int
    num_layers: int
    dropout_rate: float
    use_qkv_bias: bool

    def __init__(self, vocab_size: int, context_length: int, emb_dim: int, num_heads: int, num_layers: int, dropout_rate: float, use_qkv_bias: bool):
        self.vocab_size = vocab_size
        self.context_length = context_length
        self.emb_dim = emb_dim
        self.num_heads = num_heads
        self.num_layers = num_layers
        self.dropout_rate = dropout_rate
        self.use_qkv_bias = use_qkv_bias

    def update(self, override_config: OverrideConfig):
        if override_config.emb_dim is not None:
            self.emb_dim = override_config.emb_dim
        if override_config.n_layers is not None:
            self.num_layers = override_config.n_layers
        if override_config.n_heads is not None:
            self.num_heads = override_config.n_heads
        if override_config.context_length is not None:
            self.context_length = override_config.context_length
        if override_config.use_qkv_bias is not None:
            self.use_qkv_bias = override_config.use_qkv_bias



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

openai_override_configs: dict[str, OverrideConfig] = {
    "gpt2-small (124M)": OverrideConfig(emb_dim=768, n_layers=12, n_heads=12, context_length=1024, use_qkv_bias=True),
    "gpt2-medium (355M)": OverrideConfig(emb_dim=1024, n_layers=24, n_heads=16),
    "gpt2-large (774M)": OverrideConfig(emb_dim=1280, n_layers=36, n_heads=20),
    "gpt2-xl (1558M)": OverrideConfig(emb_dim=1600, n_layers=48, n_heads=25),
}
