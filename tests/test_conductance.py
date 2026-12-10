from dataclasses import replace
import unittest

import torch

from neurosim_gpu.conductance import ConductanceLIFRuntime, ConductanceParameters, ConductanceState
from neurosim_gpu.topology import SparseTopology


def isolated(n=1, device="cpu", **overrides):
    empty = torch.empty(0, device=device, dtype=torch.long)
    graph = SparseTopology.from_edges(n, empty, empty, torch.empty(0, device=device, dtype=torch.float64))
    return graph, ConductanceParameters.homogeneous(n, device=device, **overrides)


class ConductanceTests(unittest.TestCase):
    def test_rest_is_exact_fixed_point(self):
        graph, parameters = isolated()
        runtime = ConductanceLIFRuntime(graph, parameters, dt_ms=.1)
        for tick in range(100):
            state = runtime.step()
        torch.testing.assert_close(state.soma_mV, torch.tensor([[-65.]], dtype=torch.float64), atol=1e-11, rtol=0)
        torch.testing.assert_close(state.dendrite_mV, state.soma_mV, atol=1e-11, rtol=0)
        self.assertFalse(bool(state.spikes.any()))

    def test_passive_cell_matches_backward_euler_closed_form(self):
        graph, parameters = isolated(coupling_nS=0., adaptation_coupling_nS=0., adaptation_jump_pA=0., threshold_mV=1000.)
        runtime = ConductanceLIFRuntime(graph, parameters, dt_ms=.25)
        retention = 200. / (200. + .25 * 10.)
        for tick in range(80):
            state = runtime.step(100.)
            expected = -65. + 10. * (1 - retention ** (tick + 1))
            self.assertAlmostEqual(state.soma_mV.item(), expected, places=10)
        self.assertAlmostEqual(state.dendrite_mV.item(), -65., places=10)

    def test_coupled_equation_matches_independent_three_by_three_solve(self):
        graph, p = isolated()
        runtime = ConductanceLIFRuntime(graph, p, dt_ms=.2)
        # Explicit backward-Euler matrix in (Vs,Vd,w), including mean synaptic conductance.
        ge = 3. * (-torch.expm1(torch.tensor(-.2 / 5., dtype=torch.float64))) / (.2 / 5.)
        gi = 2. * (-torch.expm1(torch.tensor(-.2 / 10., dtype=torch.float64))) / (.2 / 10.)
        matrix = torch.tensor([[1015., -5., 1.], [-5., 1015. + ge + gi, 0.], [-.004, 0., 1.002]], dtype=torch.float64)
        rhs = torch.tensor([-65000. - 650. + 60., -65000. - 650. - 80. * gi + 20., .26], dtype=torch.float64)
        expected = torch.linalg.solve(matrix, rhs)
        state = runtime.step(60., dendrite_current_pA=20., excitatory_jump_nS=3., inhibitory_jump_nS=2.)
        torch.testing.assert_close(state.soma_mV[0, 0], expected[0], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(state.dendrite_mV[0, 0], expected[1], atol=1e-12, rtol=1e-12)
        torch.testing.assert_close(state.adaptation_pA[0, 0], expected[2], atol=1e-12, rtol=1e-12)

    def test_synaptic_decay_and_reversal_effects(self):
        graph, p = isolated(coupling_nS=0.)
        excitatory = ConductanceLIFRuntime(graph, p, dt_ms=.1)
        inhibitory = ConductanceLIFRuntime(graph, p, dt_ms=.1)
        e = excitatory.step(excitatory_jump_nS=5.)
        i = inhibitory.step(inhibitory_jump_nS=5.)
        self.assertGreater(e.dendrite_mV.item(), -65.)
        self.assertLess(i.dendrite_mV.item(), -65.)
        self.assertEqual(e.soma_mV.item(), i.soma_mV.item())
        self.assertAlmostEqual(e.excitatory_nS.item(), 5. * __import__("math").exp(-.1 / 5), places=12)
        self.assertAlmostEqual(i.inhibitory_nS.item(), 5. * __import__("math").exp(-.1 / 10), places=12)

    def test_threshold_reset_and_adaptation_jump(self):
        graph, p = isolated(coupling_nS=0., adaptation_coupling_nS=0.)
        runtime = ConductanceLIFRuntime(graph, p, dt_ms=1.)
        state = runtime.step(5000.)
        self.assertTrue(state.spikes.item())
        self.assertEqual(state.soma_mV.item(), -65.)
        self.assertEqual(state.adaptation_pA.item(), 40.)
        state = runtime.step()
        self.assertAlmostEqual(state.adaptation_pA.item(), 40. * 100 / 101, places=12)

    def test_previous_spike_arrives_next_tick_with_source_sign(self):
        src, dst = torch.tensor([0, 1]), torch.tensor([2, 2])
        graph = SparseTopology.from_edges(3, src, dst, torch.tensor([2., -3.], dtype=torch.float64))
        p = ConductanceParameters.homogeneous(3, coupling_nS=0., adaptation_coupling_nS=0.)
        runtime = ConductanceLIFRuntime(graph, p, dt_ms=1.)
        state = runtime.step(torch.tensor([[5000., 5000., 0.]], dtype=torch.float64))
        self.assertTrue(bool(state.spikes[0, :2].all()))
        self.assertEqual(state.excitatory_nS.sum().item(), 0.)
        state = runtime.step()
        self.assertAlmostEqual(state.excitatory_nS[0, 2].item(), 2 * __import__("math").exp(-1 / 5), places=12)
        self.assertAlmostEqual(state.inhibitory_nS[0, 2].item(), 3 * __import__("math").exp(-1 / 10), places=12)

    def test_mixed_source_sign_is_rejected(self):
        graph = SparseTopology.from_edges(3, torch.tensor([0, 0]), torch.tensor([1, 2]), torch.tensor([1., -1.], dtype=torch.float64))
        with self.assertRaisesRegex(ValueError, "source's sign"):
            ConductanceLIFRuntime(graph, ConductanceParameters.homogeneous(3), dt_ms=.1)

    def test_invalid_input_rejects_without_state_mutation(self):
        graph, p = isolated()
        runtime = ConductanceLIFRuntime(graph, p, dt_ms=.1)
        before = runtime.state
        for kwargs in (dict(soma_current_pA=float("nan")), dict(excitatory_jump_nS=-1.), dict(inhibitory_jump_nS=torch.zeros(2, 1))):
            with self.assertRaises(ValueError): runtime.step(**kwargs)
            self.assertIs(runtime.state, before)
            self.assertEqual(runtime.tick, 0)

    def test_weight_mutation_rejected(self):
        graph, p = isolated()
        runtime = ConductanceLIFRuntime(graph, p, dt_ms=.1)
        graph.apply_source_weights_(graph.weight.clone())
        with self.assertRaisesRegex(ValueError, "fixed"): runtime.step()

    def test_invalid_parameters_rejected(self):
        for values in (dict(soma_capacitance_pF=0), dict(coupling_nS=-1),
                       dict(adaptation_tau_ms=float("nan")), dict(reset_mV=-40)):
            with self.assertRaises(ValueError): ConductanceParameters.homogeneous(1, **values)
        graph, p = isolated()
        with self.assertRaises(ValueError): ConductanceLIFRuntime(graph, p, dt_ms=0.)

    def test_initial_state_is_copied_and_batch_isolated(self):
        graph, p = isolated()
        original = ConductanceLIFRuntime(graph, p, dt_ms=.1, batch=2)
        other = ConductanceLIFRuntime(graph, p, dt_ms=.1, batch=2, initial_state=original.state)
        original.state.soma_mV[0, 0] = -64.
        self.assertEqual(other.state.soma_mV[0, 0].item(), -65.)
        state = other.step(torch.tensor([[100.], [0.]], dtype=torch.float64))
        self.assertGreater(state.soma_mV[0, 0].item(), state.soma_mV[1, 0].item())

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cpu_cuda_reference_agreement(self):
        cpu = ConductanceLIFRuntime(*isolated(), dt_ms=.1)
        gpu = ConductanceLIFRuntime(*isolated(device="cuda"), dt_ms=.1)
        for tick in range(60):
            for runtime in (cpu, gpu):
                runtime.step(500., excitatory_jump_nS=1. if tick == 5 else 0.)
            for name in ("soma_mV", "dendrite_mV", "adaptation_pA", "excitatory_nS", "inhibitory_nS"):
                torch.testing.assert_close(getattr(cpu.state, name), getattr(gpu.state, name).cpu(), rtol=1e-12, atol=1e-11)
            self.assertTrue(torch.equal(cpu.state.spikes, gpu.state.spikes.cpu()))


if __name__ == "__main__":
    unittest.main()
