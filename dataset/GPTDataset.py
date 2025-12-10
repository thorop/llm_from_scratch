# python3

from typing import List, Tuple

import torch
from tokenizer.ITokenizer import ITokenizer
from torch.utils.data import DataLoader, Dataset


class GPTDataset(Dataset):

    input_ids: List[torch.Tensor]
    target_ids: List[torch.Tensor]

    def __init__(self, tokenizer: ITokenizer, text: str, max_length: int, stride: int):
        self.input_ids = []
        self.target_ids = []

        tokens = tokenizer.encode(text)

        for i in range(0, len(tokens) - max_length, stride):
            raw_input_ids = tokens[i : i + max_length]
            raw_target_ids = tokens[i + 1 : i + max_length + 1]
            self.input_ids.append(torch.tensor(raw_input_ids))
            self.target_ids.append(torch.tensor(raw_target_ids))

    def __len__(self) -> int:
        return len(self.input_ids)

    def __getitem__(self, index: int) -> Tuple[torch.Tensor, torch.Tensor]:
        return self.input_ids[index], self.target_ids[index]


def create_dataloader(
    text: str,
    tokenizer: ITokenizer,
    batch_size: int = 4,
    max_length: int = 1024,
    stride: int = 128,
    shuffle: bool = True,
    drop_last: bool = True,
    num_workers: int = 0,
) -> DataLoader:
    dataset = GPTDataset(tokenizer, text, max_length, stride)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        drop_last=drop_last,
    )
