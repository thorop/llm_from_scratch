# python3

import unittest

from dataset.GPTDataset import GPTDataset

from tokenizer.SimpleTokenizer import SimpleTokenizer


class GPTDatasetTest(unittest.TestCase):

    def test_init(self) -> None:
        vocab = {"a": 1, "b": 2, "I": 3, "have": 4}
        tokenizer = SimpleTokenizer(vocab)
        text = "I have"
        dataset = GPTDataset(tokenizer, text, max_length=1, stride=1)

        self.assertEqual(len(dataset), 1)


if __name__ == "__main__":
    unittest.main()
