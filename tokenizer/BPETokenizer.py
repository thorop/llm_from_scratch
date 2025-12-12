# python3

import tiktoken
from tokenizer.ITokenizer import ITokenizer


class BPETokenizer(ITokenizer):
    tokenizer: tiktoken.Encoding

    def __init__(self) -> None:
        self.tokenizer = tiktoken.get_encoding("gpt2")

    def encode(self, text: str) -> list[int]:
        return self.tokenizer.encode(text)

    def decode(self, tokens: list[int]) -> str:
        return self.tokenizer.decode(tokens)

    pass
