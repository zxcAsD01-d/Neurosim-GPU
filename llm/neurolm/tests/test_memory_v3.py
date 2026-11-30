"""No answer leakage, exact supervision masks and stateful loss gradients."""
from pathlib import Path
import re
import sys
import contextlib
import io
import unittest
from unittest.mock import patch

import numpy as np
import torch
from tokenizers import Tokenizer

from neurolm.experiments.memory_v3_data import fact_order, make_cases, sample_value, training_batch
from neurolm.experiments.train_memory_v3 import memory_loss, parse_args
from neurolm.stateful import forward_chunk
from test_stateful import tiny_model


class MemoryDataTests(unittest.TestCase):
    def test_fact_order_has_no_fixed_target_position_and_keeps_updates_causal(self):
        rng = np.random.default_rng(113)
        positions = [fact_order(rng, "lookup", True).index(0) for _ in range(120)]
        self.assertEqual(set(positions), {0, 1, 2})
        for _ in range(50):
            order = fact_order(rng, "update", True)
            self.assertEqual(set(order), {0, 1, 2, 3})
            self.assertLess(order.index(0), order.index(3))

    def test_near_curriculum_preserves_pairs_and_exact_context_length(self):
        tok = Tokenizer.from_file(str(Path(__file__).parents[1] / "src/neurolm/assets/tokenizer_16k.json"))
        noise = np.full(4096, tok.encode("风").ids[0], dtype=np.uint16)
        cases = make_cases(tok, noise, np.random.default_rng(23), 512, 12, "train",
                           value_partition="checksum", shuffle_facts=True, near_fraction=1)
        for first, second in zip(cases[::2], cases[1::2]):
            self.assertEqual(first.query, second.query)
            for case in (first, second):
                self.assertEqual(len(case.prefix), 512)
                self.assertNotIn("资料", tok.decode(case.prefix[:256]))
                self.assertIn(case.text, tok.decode(case.prefix))

    def test_checksum_values_are_disjoint_and_balance_leading_digits(self):
        all_values = {split: set() for split in ("train", "dev", "test")}
        for number in range(100, 1000):
            bucket = sum(map(int, str(number))) % 10
            split = "train" if bucket < 8 else "dev" if bucket == 8 else "test"
            all_values[split].add(number)
        for split, expected in (("train", 80), ("dev", 10), ("test", 10)):
            counts = [sum(number // 100 == digit for number in all_values[split]) for digit in range(1, 10)]
            self.assertEqual(counts, [expected] * 9)
            for place in (1, 10):
                counts = [sum(number // place % 10 == digit for number in all_values[split]) for digit in range(10)]
                self.assertEqual(counts, [len(all_values[split]) // 10] * 10)
            rng = np.random.default_rng(81)
            for _ in range(64):
                number = int(re.search(r"\d+$", sample_value(rng, split, "checksum")).group())
                self.assertIn(number, all_values[split])
        self.assertFalse(all_values["train"] & all_values["dev"])
        self.assertFalse(all_values["train"] & all_values["test"])

    def test_final_test_is_evaluation_only(self):
        arguments = ["train_memory_v3", "--source", "/source", "--data-dir", "/data", "--run-dir", "/run"]
        with patch.object(sys, "argv", arguments + ["--eval-split", "test"]):
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                parse_args()
        with patch.object(sys, "argv", arguments + ["--eval-only", "--eval-split", "test", "--model-state", "/best.pt"]):
            self.assertEqual(parse_args().eval_split, "test")

    def test_pairs_splits_and_masks(self):
        path = Path(__file__).parents[1] / "src/neurolm/assets/tokenizer_16k.json"
        tok = Tokenizer.from_file(str(path))
        noise = np.full(4096, tok.encode("风").ids[0], dtype=np.uint16)
        for split, low, high in (("train", 100, 700), ("dev", 700, 850), ("test", 850, 1000)):
            cases = make_cases(tok, noise, np.random.default_rng(55), 256, 12, split)
            self.assertEqual({case.kind for case in cases}, {"lookup", "update", "two_hop"})
            for first, second in zip(cases[::2], cases[1::2]):
                self.assertEqual(first.query, second.query)
                self.assertNotEqual(first.text, second.text)
                self.assertNotEqual(first.prefix, second.prefix)
                for case in (first, second):
                    self.assertEqual(len(case.prefix), 256)
                    self.assertNotIn(case.text, tok.decode(case.query))
                    self.assertIn(case.text, tok.decode(case.prefix))
                    digits = int(re.search(r"\d+$", case.text).group())
                    self.assertTrue(low <= digits < high)
            ids, weights = training_batch(cases, tok.token_to_id("<eos>"), "cpu")
            for index, case in enumerate(cases):
                selected = ids[index, 1:][weights[index].bool()].tolist()
                self.assertEqual(selected, case.answer)
                self.assertEqual(int(weights[index, :255].sum()), 0)

    def test_weighted_loss_matches_unbroken_sequence(self):
        model = tiny_model()
        ids = torch.randint(0, 41, (2, 21))
        weights = torch.zeros(2, 20)
        weights[0, -3:] = 1
        weights[1, -5:] = 1
        actual = memory_loss(model, ids, weights, 7)
        hidden, _ = forward_chunk(model, ids[:, :-1])
        valid = weights.bool()
        logits = torch.nn.functional.linear(hidden[valid], model.neocortex.in_embed.weight)
        expected = torch.nn.functional.cross_entropy(logits.float(), ids[:, 1:][valid])
        torch.testing.assert_close(actual, expected, atol=2e-5, rtol=2e-5)
        actual.backward()
        self.assertGreater(float(model.hippocampus[0].ec_qkv.weight.grad.abs().sum()), 0)


if __name__ == "__main__":
    unittest.main()
