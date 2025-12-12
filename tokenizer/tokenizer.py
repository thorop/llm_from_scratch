# python3

import re
from abc import ABC, abstractmethod

import torch

import tiktoken


class ITokenizer(ABC):
    @abstractmethod
    def encode(self, text: str) -> list[int]:
        pass

    @abstractmethod
    def decode(self, tokens: list[int]) -> str:
        pass


class BPETokenizer(ITokenizer):
    tokenizer: tiktoken.Encoding

    def __init__(self) -> None:
        self.tokenizer = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)


the_verdict_path: str = (
    "/Users/orichard/Documents/Work/LLM/from_scratch/the_verdict.txt"
)


class SimpleTokenizer(ITokenizer):

    str_to_int: dict[str, int]
    int_to_str: dict[int, str]

    unknown_token: str = "<|unk|>"
    end_of_text_token: str = "<|endoftext|>"

    def __init__(self, vocab: dict[str, int]):
        self.str_to_int = vocab
        self.int_to_str = {int: string for string, int in vocab.items()}

    def encode(self, text: str) -> list[int]:
        words = SimpleTokenizer._text_to_words(text)
        words = [
            item if item in self.str_to_int else SimpleTokenizer.unknown_token
            for item in words
        ]
        tokens = [self.str_to_int[word] for word in words]
        return tokens

    def decode(self, tokens: list[int]) -> str:
        text = " ".join(
            [
                self.int_to_str.get(token, SimpleTokenizer.unknown_token)
                for token in tokens
            ]
        )
        return re.sub(r'\s+([,.?!"()\'])', r"\1", text)

    @staticmethod
    def _text_to_words(text: str) -> list[str]:
        words = re.split(r'([,.:;?_!"()\']|--|\s)', text)
        words = [item for item in words if item.strip()]

        return words

    @staticmethod
    def _text_to_vocab(text: str) -> dict[str, int]:
        words = SimpleTokenizer._text_to_words(text)

        all_words = sorted(set(words))
        all_words.extend(
            [SimpleTokenizer.end_of_text_token, SimpleTokenizer.unknown_token]
        )
        vocab = {token: integer for integer, token in enumerate(all_words)}

        return vocab

def text_to_token_ids(tokenizer: ITokenizer, text: str) -> torch.Tensor:
    token_ids = tokenizer.encode(text)
    return torch.tensor(token_ids).unsqueeze(0)

def token_ids_to_text(tokenizer: ITokenizer, token_ids: torch.Tensor) -> str:
    flatten_ids = token_ids.squeeze(0).tolist()
    return tokenizer.decode(flatten_ids)
