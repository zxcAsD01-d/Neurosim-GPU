"""Small release checks for equations, state and artifact integrity."""
from __future__ import annotations

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from neurolm.checkpoint import export_checkpoint, keep_dynamics_fp32, load_model
from neurolm.download import checked_relative_path, download_variant, sha256_file, verify_file
from neurolm.model import CorticoHippocampalLM, HippocampalUnit, SpatialCorticalBand, SpatialNeurogenesisLM, ca3_chunkwise_ltp
from neurolm.streaming import init_state, step


class EquationTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(7)
        torch.set_num_threads(1)

    def test_cortical_scan_matches_single_token_state(self):
        band = SpatialCorticalBand(16, 8, 20).eval()
        inputs = torch.randn(2, 9, 16)
        with torch.inference_mode():
            expected = band(inputs)
            state = tuple(torch.zeros(2, 8) for _ in range(3))
            outputs = []
            for index in range(inputs.shape[1]):
                output, state = band.step_o1(inputs[:, index], state)
                outputs.append(output)
            actual = torch.stack(outputs, dim=1)
        torch.testing.assert_close(actual, expected, atol=1e-6, rtol=1e-5)

    def test_ca3_chunkwise_matches_delta_rule(self):
        q, p = [F.normalize(torch.rand(2, 2, 12, 4), dim=-1) for _ in range(2)]
        v = torch.randn_like(q)
        eta = torch.rand(2, 2, 12) * 0.4
        decay = torch.tensor([0.98, 0.995])
        actual, matrix = ca3_chunkwise_ltp(q, p, v, eta, decay, C=4)
        memory = torch.zeros(2, 2, 4, 4)
        expected = []
        for index in range(12):
            memory = memory * decay.view(1, 2, 1, 1)
            error = v[:, :, index] - torch.einsum("bhij,bhj->bhi", memory, p[:, :, index])
            memory += torch.einsum("bhi,bhj->bhij", eta[:, :, index, None] * error, p[:, :, index])
            expected.append(torch.einsum("bhij,bhj->bhi", memory, q[:, :, index]))
        torch.testing.assert_close(actual, torch.stack(expected, dim=2), atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(matrix, memory, atol=1e-6, rtol=1e-5)

    def test_streaming_is_split_invariant_and_state_size_is_fixed(self):
        model = CorticoHippocampalLM(SpatialNeurogenesisLM(32, 16, 1, 8)).eval()
        unit = HippocampalUnit(16, 2, 4)
        torch.nn.init.normal_(unit.ca1_out.weight, std=0.1)
        model.hippocampus.append(unit)
        state, split_state = init_state(model, 2), init_state(model, 2)
        before = sum(t.numel() for group in (state.cortex, state.hippocampus) for values in group for t in values)
        tokens = torch.randint(0, 32, (2, 11))
        outputs = [step(model, tokens[:, i], state) for i in range(11)]
        chunks = (tokens[:, :4], tokens[:, 4:])
        split_outputs = [step(model, chunk[:, i], split_state) for chunk in chunks for i in range(chunk.shape[1])]
        torch.testing.assert_close(torch.stack(outputs), torch.stack(split_outputs), atol=0, rtol=0)
        self.assertGreater(float(state.hippocampus[0][0].abs().sum()), 0)
        after = sum(t.numel() for group in (state.cortex, state.hippocampus) for values in group for t in values)
        self.assertEqual(before, after)
        state.reset_hippocampus()
        self.assertEqual(float(state.hippocampus[0][0].abs().sum()), 0)


class ArtifactTests(unittest.TestCase):
    def test_export_strips_text_and_preserves_tensor_values(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            neo = SpatialNeurogenesisLM(32, 16, 1, 8)
            tensors = {k: v.half() for k, v in neo.state_dict().items()}
            source = root / "local.pt"
            torch.save({"state_dict_fp16": tensors, "n_bands": 1,
                        "generations": ["PRIVATE_TEST_SENTINEL"], "source_checkpoint": "/private/source.pt"}, source)
            export_checkpoint(source, root / "export", "unit-test")
            config = (root / "export/config.json").read_text()
            self.assertNotIn("PRIVATE_TEST_SENTINEL", config)
            self.assertNotIn("/private", config)
            model = load_model(root / "export")
            for name, tensor in model.neocortex.state_dict().items():
                torch.testing.assert_close(tensor, tensors[name].to(tensor.dtype), rtol=0, atol=0)

    def test_download_pins_revision_and_rejects_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            cached = root / "cached"
            cached.write_bytes(b"verified artifact")
            manifest = {"repo_id": "test/model", "revision": "a" * 40,
                        "variants": {"sample": {"files": [{"path": "variants/sample/model.safetensors",
                            "local_path": "model.safetensors", "sha256": sha256_file(cached)}]}}}
            with patch("huggingface_hub.hf_hub_download", return_value=str(cached)) as download:
                target = download_variant("sample", root / "weights", manifest)
                self.assertEqual(download.call_args.kwargs["revision"], "a" * 40)
            self.assertEqual((target / "model.safetensors").read_bytes(), cached.read_bytes())
            cached.write_bytes(b"corrupted")
            with self.assertRaisesRegex(ValueError, "SHA256 mismatch"):
                verify_file(cached, manifest["variants"]["sample"]["files"][0]["sha256"])

    def test_download_paths_cannot_escape_output(self):
        for path in ("../outside", "/absolute", "dir/../../outside", "..\\outside", "C:/outside"):
            with self.subTest(path=path), self.assertRaises(ValueError):
                checked_relative_path(path)


if __name__ == "__main__":
    unittest.main()
