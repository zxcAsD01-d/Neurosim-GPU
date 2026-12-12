import importlib.util
from pathlib import Path
import sys
import unittest

import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from neurosim_gpu.metrics import efficacy_drift

PAPER = ROOT / 'paper/local_plasticity_v040'
spec = importlib.util.spec_from_file_location('audit', PAPER / 'audit.py')
audit = importlib.util.module_from_spec(spec)
spec.loader.exec_module(audit)


class DriftTests(unittest.TestCase):
    def test_sign_zero_and_no_cancellation(self):
        initial = torch.tensor([2., -3., 1.])
        states = torch.tensor([[0., -5., 7.], [-2., 3., 5.]])
        mask = torch.tensor([True, True, False])
        torch.testing.assert_close(efficacy_drift(initial, states, mask), torch.tensor([2., 0.]))

    def test_phase_dimensions(self):
        initial = torch.tensor([1., 2.], dtype=torch.float16)
        result = efficacy_drift(initial, initial.expand(4, 5, 2), torch.ones(2, dtype=torch.bool))
        self.assertEqual(result.shape, (4, 5))
        self.assertEqual(result.dtype, torch.float32)
        self.assertEqual(result.sum().item(), 0.)

    def test_invalid_inputs(self):
        initial = torch.ones(2)
        valid = initial.bool()
        for sample, mask in ((initial, initial), (initial, ~valid), (initial, valid[:1]),
                             (initial[:1], valid), (initial.double(), valid), (initial*float('nan'), valid)):
            with self.subTest(mask=mask), self.assertRaises(ValueError):
                efficacy_drift(initial, sample, mask)

    def test_real_wiring_archive(self):
        import numpy as np
        folder = PAPER / 'anc/topology_factorial/evidence'
        with np.load(folder / 'sparse-00.npz') as d:
            mask = (d['src'] >= 24) & (d['src'] < 28)
            w = d['weights'][0]
            expected = np.abs(np.abs(w[..., mask])-np.abs(d['initial'][0, mask])).mean(axis=-1)
            actual = efficacy_drift(torch.from_numpy(d['initial'][0]), torch.from_numpy(w), torch.from_numpy(mask))
            np.testing.assert_allclose(actual.numpy(), expected, rtol=1e-13, atol=1e-15)

    def test_audit_fails_on_different_data(self):
        for bad in (float('nan'), float('inf'), 1.01, '1'):
            with self.assertRaises(ValueError):
                audit.compare({'x': [bad]}, {'x': [1.]})
        with self.assertRaises(ValueError):
            audit.compare([], [3])
        with self.assertRaises(ValueError):
            audit.compare({'counts': [True]}, {'counts': [1]})

    def test_manifest_and_protocol(self):
        self.assertIn('main.tex', audit.validate_files(PAPER))
        audit.validate_design(PAPER / 'anc/topology_factorial')
