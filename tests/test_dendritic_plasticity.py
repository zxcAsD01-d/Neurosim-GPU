from dataclasses import replace
import unittest

import torch

from neurosim_gpu import (
    DendriticDopamineMatrixRuntime, DendriticDopaminePELSRuntime,
    DendriticDynamics, DendriticMatrixRuntime, DendriticPlasticityConfig,
    DopamineMatrixRuntime, DopaminePlasticityConfig, DopamineReceptors, Dynamics,
    RegionalDopamineField, SparseTopology, capture_runtime, restore_runtime,
)


def make_runtime(*, device="cpu", dtype=torch.float64, pels=None, batch=1, **options):
    def tensor(value):
        return torch.tensor(value, dtype=dtype, device=device)
    graph = SparseTopology.from_edges(
        4, torch.tensor([0, 0, 1, 2], device=device),
        torch.tensor([1, 2, 3, 3], device=device), tensor([.12, .10, -.08, .09]))
    model = DendriticDynamics.from_time_constants(
        Dynamics(tensor([.7] * 4), tensor([.8] * 4)),
        dt=1., tau_dendrite=4., tau_adaptation=25., coupling=.5, adaptation_strength=.3)
    chemistry = RegionalDopamineField(
        tensor([.5]), tensor([.2]), tensor([0.]), tensor([[1.]]),
        torch.empty(0, dtype=torch.long, device=device),
        torch.empty(0, dtype=torch.long, device=device), tensor([]), dt=1., burst_gain=.8)
    defaults = dict(drive_scale=0., learning_rate=.1, depression_scale=0.,
                    pre_trace_decay=0., post_trace_decay=0., eligibility_decay=0.)
    defaults.update(options)
    cls = DendriticDopamineMatrixRuntime if pels is None else DendriticDopaminePELSRuntime
    extra = {} if pels is None else {"theta": pels}
    return cls(
        graph, model, tensor([[.4] * 4] * batch), chemistry=chemistry,
        receptors=DopamineReceptors(tensor([1.] * 4), tensor([0.] * 4),
                                   tonic_concentration=.5, d1_half_saturation=.5),
        neuron_region=torch.zeros(4, dtype=torch.long, device=device),
        config=DendriticPlasticityConfig(**defaults), **extra)


class DendriticPlasticityTests(unittest.TestCase):
    def outcome(self, runtime, value):
        return runtime.state.new_full((runtime.state.shape[0], 1), value)

    def test_unmodulated_matches_three_state_core(self):
        local = make_runtime(learning_rate=0.)
        reference = DendriticMatrixRuntime(local.topology, local.compartment_dynamics, local.state.clone())
        for tick in range(30):
            drive, dend = .2 + .05 * (tick % 3), .1
            local.step(drive, dendritic_drive=dend, rpe=self.outcome(local, 0.))
            reference.step(drive, dendritic_drive=dend)
            for name in ("state", "dendritic_state", "adaptation_state"):
                torch.testing.assert_close(getattr(local, name), getattr(reference, name), rtol=0, atol=0)

    def test_neutral_compartments_match_point_chemistry_runtime(self):
        local = make_runtime(drive_scale=.8, log_gain_scale=.1, chemistry_interval=2, dopamine_delay_steps=2)
        local.compartment_dynamics = replace(
            local.compartment_dynamics, coupling=torch.zeros(4, dtype=torch.float64),
            adaptation_strength=torch.zeros(4, dtype=torch.float64))
        cfg = {name: getattr(local.config, name) for name in DopaminePlasticityConfig.__dataclass_fields__}
        graph = SparseTopology.from_edges(4, local.topology.src, local.topology.dst, local.topology.weight.clone())
        point = DopamineMatrixRuntime(
            graph, local.dynamics, local.state.clone(), chemistry=local.chemistry,
            receptors=local.receptors, neuron_region=local.neuron_region, config=DopaminePlasticityConfig(**cfg))
        for tick in range(40):
            rpe = self.outcome(local, 1. if tick % 5 == 0 else -.2)
            local.step(.2, rpe=rpe); point.step(.2, rpe=rpe)
            for name in ("state", "concentration", "eligibility"):
                torch.testing.assert_close(getattr(local, name), getattr(point, name), rtol=0, atol=0)
            torch.testing.assert_close(local.topology.weight, point.topology.weight, rtol=0, atol=0)

    def test_dense_one_tick_rule_and_signed_magnitude_update(self):
        runtime = make_runtime()
        model = runtime.compartment_dynamics
        previous, weight = runtime.state.clone(), runtime.topology.weight.clone()
        current = previous @ runtime.topology.dense_matrix().T
        d = (1 - model.dendrite_decay) * torch.tanh(current + .1)
        u = (1 - model.coupling) * current + model.coupling * d
        s = (.7 * previous + .3 * .8 * torch.tanh(u + .2)).clamp(0, 1)
        e = previous[:, runtime.topology.src.long()] * s[:, runtime.topology.dst.long()]
        concentration = .5 + .8
        gate = concentration / (concentration + .5) - .5
        expected = weight + .1 * weight.sign() * gate * e[0]
        runtime.step(.2, dendritic_drive=.1, rpe=self.outcome(runtime, 1.))
        torch.testing.assert_close(runtime.state, s)
        torch.testing.assert_close(runtime.dendritic_state, d)
        torch.testing.assert_close(runtime.adaptation_state, (1 - model.adaptation_decay) * s)
        torch.testing.assert_close(runtime.eligibility, e[0])
        torch.testing.assert_close(runtime.topology.weight, expected)
        self.assertTrue(bool((runtime.topology.weight.abs() > weight.abs()).all()))

    def test_outcome_changes_only_following_transition(self):
        burst, dip = make_runtime(drive_scale=1.), make_runtime(drive_scale=1.)
        for value, runtime in ((1., burst), (-1., dip)):
            runtime.step(.2, dendritic_drive=.1, rpe=self.outcome(runtime, value))
        for name in ("state", "dendritic_state", "adaptation_state"):
            torch.testing.assert_close(getattr(burst, name), getattr(dip, name), rtol=0, atol=0)
        self.assertFalse(torch.equal(burst.topology.weight, dip.topology.weight))
        burst.step(.2, rpe=self.outcome(burst, 0.)); dip.step(.2, rpe=self.outcome(dip, 0.))
        self.assertFalse(torch.equal(burst.state, dip.state))

    def test_zero_tonic_has_no_weight_change(self):
        runtime = make_runtime()
        initial = runtime.topology.weight.clone()
        for tick in range(20):
            runtime.step(.2, rpe=self.outcome(runtime, 0.))
        torch.testing.assert_close(runtime.topology.weight, initial, rtol=0, atol=0)

    def test_local_postsynaptic_ablation(self):
        for factor in ("soma", "dendrite", "coincidence"):
            with self.subTest(factor=factor):
                runtime = make_runtime(postsynaptic_factor=factor, learning_rate=0.)
                pre = runtime.state.clone()
                runtime.step(.2, dendritic_drive=.1, rpe=self.outcome(runtime, 0.))
                post = runtime.state
                if factor == "dendrite":
                    post = runtime.dendritic_state.clamp(0, 1)
                elif factor == "coincidence":
                    post = post * runtime.dendritic_state.clamp(0, 1)
                expected = pre[:, runtime.topology.src.long()] * post[:, runtime.topology.dst.long()]
                torch.testing.assert_close(runtime.eligibility, expected[0])

    def check_pels(self, device):
        matrix, pels = make_runtime(device=device), make_runtime(device=device, pels=0.)
        for tick in range(50):
            reward = 1. if tick % 7 == 0 else -.1
            for runtime in (matrix, pels):
                runtime.step(.2, dendritic_drive=.1, rpe=self.outcome(runtime, reward))
            for name in ("state", "dendritic_state", "adaptation_state", "concentration", "eligibility"):
                torch.testing.assert_close(getattr(matrix, name), getattr(pels, name), rtol=2e-12, atol=2e-13)
            torch.testing.assert_close(matrix.topology.weight, pels.topology.weight, rtol=2e-12, atol=2e-13)
            exact = pels.emitted_state @ pels.topology.dense_matrix().T
            torch.testing.assert_close(pels.persistent_current, exact, rtol=2e-12, atol=2e-13)

    def test_theta_zero_matches_matrix_cpu(self):
        self.check_pels("cpu")

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_theta_zero_matches_matrix_cuda(self):
        self.check_pels("cuda")

    def test_no_emission_still_refreshes_changed_weights(self):
        runtime = make_runtime(pels=100.)
        emitted = runtime.emitted_state.clone()
        for tick in range(5):
            runtime.step(.2, rpe=self.outcome(runtime, 1.))
            torch.testing.assert_close(runtime.emitted_state, emitted, rtol=0, atol=0)
            expected = emitted @ runtime.topology.dense_matrix().T
            torch.testing.assert_close(runtime.persistent_current, expected, rtol=1e-14, atol=1e-14)

    def test_external_weight_change_refreshes_before_transition(self):
        runtime = make_runtime(pels=0., learning_rate=0.)
        runtime.topology.apply_source_weights_(runtime.topology.weight * 2)
        reference = DendriticMatrixRuntime(runtime.topology, runtime.compartment_dynamics, runtime.state.clone())
        expected = reference.step(.2, dendritic_drive=.1)
        runtime.step(.2, dendritic_drive=.1, rpe=self.outcome(runtime, 0.))
        torch.testing.assert_close(runtime.state, expected, rtol=0, atol=0)

    def test_checkpoint_resumes_all_states_traces_and_delay(self):
        for theta in (None, .02):
            with self.subTest(theta=theta):
                original = make_runtime(pels=theta, dopamine_delay_steps=3, chemistry_interval=2)
                resumed = make_runtime(pels=theta, dopamine_delay_steps=3, chemistry_interval=2)
                for tick in range(7):
                    original.step(.2, dendritic_drive=.1, rpe=self.outcome(original, 1.))
                restore_runtime(resumed, capture_runtime(original), strict_runtime_type=True)
                for tick in range(12):
                    for runtime in (original, resumed):
                        runtime.step(.2, dendritic_drive=.1, rpe=self.outcome(runtime, -.2))
                    for name in ("state", "dendritic_state", "adaptation_state", "eligibility", "concentration"):
                        torch.testing.assert_close(getattr(original, name), getattr(resumed, name), rtol=0, atol=0)
                    torch.testing.assert_close(original.topology.weight, resumed.topology.weight, rtol=0, atol=0)

    def test_delay_and_chemistry_boundary_are_preserved(self):
        runtime = make_runtime(dopamine_delay_steps=2, chemistry_interval=2)
        initial = runtime.topology.weight.clone()
        for tick in range(3):
            runtime.step(.2, rpe=self.outcome(runtime, 1. if tick == 0 else 0.))
            torch.testing.assert_close(runtime.topology.weight, initial, rtol=0, atol=0)
        runtime.step(.2, rpe=self.outcome(runtime, 0.))
        self.assertFalse(torch.equal(runtime.topology.weight, initial))

    def test_invalid_input_rejects_before_mutation(self):
        for kwargs in ({"drive": float("nan")}, {"dendritic_drive": torch.zeros(2, 4)},
                       {"rpe": torch.tensor([[float("nan")]], dtype=torch.float64)}):
            runtime = make_runtime(pels=.02)
            before = capture_runtime(runtime)
            inputs = dict(drive=.2, rpe=self.outcome(runtime, 1.)); inputs.update(kwargs)
            with self.assertRaises(ValueError):
                runtime.step(**inputs)
            after = capture_runtime(runtime)
            for name in before["tensors"]:
                torch.testing.assert_close(before["tensors"][name], after["tensors"][name], rtol=0, atol=0)
            torch.testing.assert_close(runtime.topology.weight, torch.tensor([.12, .10, -.08, .09], dtype=torch.float64))

    def test_shared_online_batch_restriction(self):
        with self.assertRaisesRegex(ValueError, "batch=1"):
            make_runtime(batch=2)
        runtime = make_runtime(batch=2, learning_rate=0.)
        runtime.step(torch.tensor([[.2], [.3]], dtype=torch.float64), rpe=self.outcome(runtime, 0.))
        self.assertFalse(torch.equal(runtime.state[0], runtime.state[1]))

    def test_no_autograd_graph_and_weight_bounds(self):
        runtime = make_runtime(learning_rate=10., minimum_weight=-.15, maximum_weight=.15)
        for tick in range(30):
            runtime.step(.5, dendritic_drive=.2, rpe=self.outcome(runtime, 1.))
        self.assertIsNone(runtime.state.grad_fn)
        self.assertIsNone(runtime.topology.weight.grad_fn)
        self.assertTrue(bool((runtime.topology.weight.abs() <= .15).all()))
        torch.testing.assert_close(runtime.topology.weight.sign(), torch.tensor([1., 1., -1., 1.], dtype=torch.float64))


if __name__ == "__main__":
    unittest.main()
