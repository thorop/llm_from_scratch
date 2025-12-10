# python3

import os
import sys
import unittest

sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from SimpleTokenizer import SimpleTokenizer


class SimpleTokenizerTest(unittest.TestCase):

    def test_encoding(self) -> None:
        vocab = {"a": 1, "b": 2, SimpleTokenizer.unknown_token: 3}

        tokenizer = SimpleTokenizer(vocab)
        encoding = tokenizer.encode("a c")
        self.assertEqual(encoding, [1, 3])

    def test_decoding(self) -> None:
        vocab = {"a": 1, "b": 2, SimpleTokenizer.unknown_token: 3}

        tokenizer = SimpleTokenizer(vocab)
        decoding = tokenizer.decode([1, 2])
        self.assertEqual(decoding, "a b")


if __name__ == "__main__":
    unittest.main()
