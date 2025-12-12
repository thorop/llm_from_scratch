#python3

THE_VERDICT_PATH = '/Users/orichard/Documents/Work/LLM/from_scratch/the_verdict.txt'

from re import split
from GPTModel import GPTModel, generate_text
from config import Config
from dataset.GPTDataset import create_dataloader as raw_create_dataloader
from tokenizer.tokenizer import text_to_token_ids, token_ids_to_text
import torch
from torch.utils.data import DataLoader
from tokenizer import BPETokenizer, ITokenizer

def load_verdict_dataset() -> str:
    with open(THE_VERDICT_PATH, 'r') as file:
        return file.read()


def create_loaders(
    text: str,
    config: Config,
    train_ratio: float,
) -> tuple[DataLoader, DataLoader]:
    split_idx = int(train_ratio * len(text))
    train_text = text[:split_idx]
    validation_text = text[split_idx:]

    return (_create_dataloader(train_text, config), _create_dataloader(validation_text, config))


def _create_dataloader(
    text: str,
    config: Config
) -> DataLoader:
    tokenizer = BPETokenizer()
    return raw_create_dataloader(
        tokenizer=tokenizer,
        batch_size=2,
        text=text,
        max_length=config.context_length,
        drop_last=True,
        shuffle=True,
        num_workers=0,
) 

def _calculate_loss_from_batch(input_batch: torch.Tensor, target_batch: torch.Tensor, model: torch.nn.Module, device:str) -> torch.Tensor:
    input_batch = input_batch.to(device)
    target_batch = target_batch.to(device)

    output = model(input_batch)
    loss = torch.nn.functional.cross_entropy(output.flatten(0,1), target_batch.flatten())
    return loss

def _calculate_loss_from_loader(
    loader: DataLoader, 
    model: torch.nn.Module, 
    device:str, 
    num_batches: int | None = None
    ) -> float:
    total_loss = 0.
    if (len(loader) == 0):
        return total_loss
    elif num_batches is None:
        num_batches = len(loader)
    else:
        num_batches = min(num_batches, len(loader))

    for i, (input_batch, target_batch) in enumerate(loader):
        if i >= num_batches:
            break
        total_loss += float(_calculate_loss_from_batch(input_batch, target_batch, model, device).item())

    return total_loss / num_batches

def _evaluate_model(
    model: torch.nn.Module,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    device: str,
    num_batches: int | None = None,
)-> tuple[float, float]:
    model.eval()
    with torch.no_grad():
        train_loss = _calculate_loss_from_loader(train_loader, model, device, num_batches)
        validation_loss = _calculate_loss_from_loader(validation_loader, model, device, num_batches)

    model.train()

    return train_loss, validation_loss

def _generate_and_print_sample(
    model: GPTModel,
    tokenizer: ITokenizer,
    device: str,
    start_context: str,
) -> None:
    model.eval()

    context_size = model.position_embedding.weight.shape[0]
    encoded = text_to_token_ids(tokenizer, start_context).to(device)

    with torch.no_grad():
        token_ids = generate_text(model, encoded, max_new_tokens=50, context_size=context_size)

    decoded_text = token_ids_to_text(tokenizer, token_ids)
    print(decoded_text.replace('\n', ' ').replace('\r', ' '))

    model.train()


def train_model(
    model: GPTModel,
    train_loader: DataLoader,
    validation_loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: str,
    num_epochs: int,
    eval_every: int,
    start_context: str,
    tokenizer: ITokenizer,
    num_batches: int | None = None,
) -> tuple[list[float], list[float], list[int]]:
    train_losses = []
    validation_losses = []
    track_token_seen = []

    num_tokens_seen = 0
    global_step = -1

    for epoch in range(num_epochs):
        model.train()

        for input_batch, target_batch in train_loader:
            model.train()
            optimizer.zero_grad()
            loss = _calculate_loss_from_batch(input_batch, target_batch, model, device)

            loss.backward()
            optimizer.step()
            
            num_tokens_seen += input_batch.numel()
            global_step += 1

            if global_step % eval_every == 0:
                train_loss, eval_loss = _evaluate_model(model, train_loader, validation_loader, device, num_batches)
                train_losses.append(train_loss)
                validation_losses.append(eval_loss)

                track_token_seen.append(num_tokens_seen)

                print(f"Ep {epoch+1} (Step {global_step:06d}): "
                      f"Train loss {train_loss:.3f}, "
                      f"Val loss {eval_loss:.3f}"
                )

        _generate_and_print_sample(model, tokenizer, device, start_context)

    return train_losses, validation_losses, track_token_seen
