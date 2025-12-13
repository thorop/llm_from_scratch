#python3

import torch
from GPTModel import GPTModel, generate
from config import Config, GPT_CONFIG_124M_SMALL_CONTEXT, GPT_CONFIG_124M, openai_override_configs
from tokenizer import BPETokenizer, token_ids_to_text, text_to_token_ids
from gpt_download import download_and_load_gpt2
from OpenAILoader import load_weights_into_gpt

import training

def train_model_example() -> GPTModel:
    config = GPT_CONFIG_124M_SMALL_CONTEXT

    torch.manual_seed(123)
    device = "cuda" if torch.cuda.is_available() else "cpu" 

    file = training.load_verdict_dataset()
    train_loader, eval_loader = training.create_loaders(file, config, 0.90)

    tokenizer = BPETokenizer()
    model = GPTModel(config)
    model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),           
        lr=0.0004, weight_decay=0.1
    )

    num_epochs = 10

    train_losses, eval_losses, tokens_seen = training.train_model(
        model, 
        train_loader, 
        eval_loader, 
        optimizer, 
        device, 
        num_epochs=num_epochs, 
        eval_every=10, 
        start_context="Every efforts move you", 
        tokenizer=tokenizer, 
        num_batches=5
    )

    return model

def load_gpt2_small_from_openai(device: str = "cpu") -> tuple[Config, GPTModel]:
    settings, params = download_and_load_gpt2(
        model_size="124M", models_dir="gpt2"
    )

    config = GPT_CONFIG_124M
    config.update(openai_override_configs["gpt2-small (124M)"])
    model = GPTModel(config).to(device)

    load_weights_into_gpt(model, params)    

    return (config, model)


def generate_text_example() -> None:
    device = "cuda" if torch.cuda.is_available() else "cpu"
    config, model = load_gpt2_small_from_openai(device)

    tokenizer = BPETokenizer()

    token_ids = generate(
        model=model,
        input=text_to_token_ids(tokenizer, "Every effort moves you").to(device),
        max_new_tokens=25,
        context_size=config.context_length,
        top_k=50,
        temperature=1.5,
    )

    print("Output text:\n", token_ids_to_text(tokenizer, token_ids))
