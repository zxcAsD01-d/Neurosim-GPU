from dataclasses import replace
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from neurosim_label_core import EventEncoder, LabelEvent, available_variants, label_names, load_model, probabilities
from neurosim_label_core.loader import ASSETS


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.models = {name: load_model(name) for name in available_variants()}
        generator = torch.Generator().manual_seed(42)
        cls.features = torch.rand(2, 9, 119, generator=generator)
        cls.dt = torch.rand(2, 9, generator=generator) * 300

    def test_manifest_and_frozen_weights(self):
        self.assertEqual(len(self.models), 3)
        for name, model in self.models.items():
            with self.subTest(name=name):
                self.assertFalse(model.training)
                self.assertFalse(any(p.requires_grad for p in model.parameters()))
                self.assertEqual(len(model.state_dict()), 34)

    def test_label_order(self):
        names = label_names()
        self.assertEqual([len(names[key]) for key in ("motivation", "emotion", "behavior")], [16, 16, 64])
        self.assertEqual(names["emotion"][0], "joy")
        self.assertEqual(names["behavior"][-1], "rage_quit")

    def test_output_heads(self):
        for name, model in self.models.items():
            with self.subTest(name=name):
                output = probabilities(model(self.features, self.dt))
                self.assertEqual(output["emo_probs"].shape, (2, 9, 16))
                self.assertEqual(output["mot_probs"].shape, (2, 9, 16))
                self.assertEqual(output["beh_probs"].shape, (2, 9, 64))
                self.assertEqual(output["probe_pol_probs"].shape, (2, 9, 3))
                for key, value in output.items():
                    self.assertTrue(torch.isfinite(value).all())
                    if key == "speak_probability":
                        self.assertTrue(((value >= 0) & (value <= 1)).all())
                    else:
                        torch.testing.assert_close(value.sum(-1), torch.ones(2, 9))

    def test_chunked_and_step_continuation(self):
        for name, model in self.models.items():
            with self.subTest(name=name):
                expected = model(self.features, self.dt)
                chunked = model.new_session(2)
                left = chunked.run(self.features[:, :4], self.dt[:, :4])
                right = chunked.run(self.features[:, 4:], self.dt[:, 4:])
                streamed = model.new_session(2)
                steps = [streamed.step(self.features[:, t], self.dt[:, t]) for t in range(9)]
                for key, value in expected.items():
                    torch.testing.assert_close(value, torch.cat([left[key], right[key]], 1), atol=2e-6, rtol=0)
                    # The last Linear sees a different GEMM shape in one-event mode.
                    torch.testing.assert_close(value, torch.stack([s[key] for s in steps], 1), atol=1e-5, rtol=0)
                for attribute in ("state", "dendritic_state", "adaptation_state"):
                    torch.testing.assert_close(getattr(chunked.runtime, attribute),
                                               getattr(streamed.runtime, attribute), atol=0, rtol=0)

    def test_reset_and_session_isolation(self):
        model = self.models["scale-1024"]
        first, second = model.new_session(2), model.new_session(2)
        baseline = first.run(self.features, self.dt)
        self.assertTrue(torch.equal(second.runtime.state, torch.full((2, 1024), 0.1)))
        first.reset()
        restored = first.run(self.features, self.dt)
        for key in baseline:
            torch.testing.assert_close(baseline[key], restored[key], atol=0, rtol=0)

    def test_time_decay_affects_predictions(self):
        model = self.models["scale-1024"]
        immediate = model(self.features, torch.zeros_like(self.dt))
        delayed = model(self.features, torch.full_like(self.dt, 86400))
        self.assertGreater(float((immediate["emo_logits"] - delayed["emo_logits"]).abs().max()), 0.001)

    def test_bad_shapes_and_values(self):
        session = self.models["scale-1024"].new_session(2)
        cases = [(self.features[:, :, :118], self.dt, "features"),
                 (self.features[:, :0], self.dt[:, :0], "nonempty"),
                 (self.features, -self.dt, "nonnegative"),
                 (self.features.double(), self.dt, "float32"),
                 (self.features * float("nan"), self.dt, "finite")]
        for features, dt, message in cases:
            with self.subTest(message=message), self.assertRaisesRegex(ValueError, message):
                session.run(features, dt)
        with self.assertRaisesRegex(ValueError, "step expects"):
            session.step(self.features, self.dt)

    def test_unknown_variant_and_unsupported_device(self):
        with self.assertRaisesRegex(ValueError, "Unknown variant"):
            load_model("does-not-exist")
        with self.assertRaisesRegex(ValueError, "CPU and CUDA"):
            load_model(device="meta")

    def test_hash_mismatch_fails_closed(self):
        with tempfile.TemporaryDirectory() as directory:
            target = Path(directory)
            (target / "manifest.json").write_bytes((ASSETS / "manifest.json").read_bytes())
            (target / "scale-1024.safetensors").write_bytes(b"corrupt")
            with patch("neurosim_label_core.loader.ASSETS", target):
                with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                    load_model()

    def test_cli_synthetic_example(self):
        example = Path(__file__).resolve().parents[1] / "examples/synthetic_events.json"
        result = subprocess.run([sys.executable, "-m", "neurosim_label_core", "--input", str(example)],
                                capture_output=True, text=True, check=True)
        payload = json.loads(result.stdout)
        self.assertEqual(payload["n_events"], 3)
        self.assertEqual(payload["variant"], "scale-1024")


class FeatureTests(unittest.TestCase):
    def setUp(self):
        self.event = LabelEvent([1 / 16] * 32 + [1 / 64] * 64, True, 0)

    def test_contract_and_recency(self):
        encoder = EventEncoder()
        first, dt = encoder.encode(self.event)
        self.assertEqual(first.shape, (119,))
        self.assertEqual(first[96:103].tolist(), [1, 0, 0, 0, 0, 0, 1])
        next_features, dt = encoder.encode(replace(self.event, is_self=False, dt_seconds=12, flags=16))
        self.assertEqual(float(next_features[99]), 1)
        self.assertEqual(float(next_features[101]), 1)
        self.assertAlmostEqual(float(next_features[102]), 0.9607894, places=6)
        encoder.reset()
        reset_features, dt = encoder.encode(replace(self.event, is_self=False))
        self.assertEqual(float(reset_features[102]), 0)

    def test_invalid_event_still_carries_time(self):
        features, dt = EventEncoder().encode(replace(self.event, flags=4, dt_seconds=120))
        self.assertEqual(int(torch.count_nonzero(features)), 0)
        self.assertEqual(float(dt), 120)

    def test_invalid_event_values(self):
        for event in (replace(self.event, probs96=[0] * 96),
                      replace(self.event, dt_seconds=-1),
                      replace(self.event, flags=-1),
                      replace(self.event, is_self="false"),
                      replace(self.event, media_type=-1)):
            with self.subTest(event=event), self.assertRaises(ValueError):
                EventEncoder().encode(event)


if __name__ == "__main__":
    unittest.main()
