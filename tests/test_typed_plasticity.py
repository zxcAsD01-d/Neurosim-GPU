"""Structural identity, independent efficacy equations and causal replay."""
import copy
from dataclasses import replace
from types import SimpleNamespace
import unittest

import torch

from neurosim_gpu import capture_runtime, restore_runtime
from neurosim_gpu.typed_plasticity import (TypedPlasticityConfig,
    TypedDendriticMatrixRuntime, TypedDendriticPELSRuntime)
from test_homeostatic_plasticity import homeostatic


def typed(*, rule="fixed_sign", device="cpu", theta=None, **options):
    base = homeostatic(device=device, scaling_strength=0., learning_rate=.1)
    config = {name: getattr(base.config, name) for name in base.config.__dataclass_fields__}
    config.update(options)
    cls = TypedDendriticMatrixRuntime if theta is None else TypedDendriticPELSRuntime
    return cls(base.topology, base.compartment_dynamics, base.state, chemistry=base.chemistry,
        receptors=base.receptors, neuron_region=base.neuron_region,
        config=TypedPlasticityConfig(**config, weight_rule=rule),
        **({} if theta is None else dict(theta=theta)))


class TypedPlasticityTests(unittest.TestCase):
    def test_fixed_identity_recovers_silent_edges_of_both_polarities(self):
        runtime = typed()
        identity = runtime.synapse_polarity.clone()
        runtime.topology.apply_source_weights_(torch.zeros_like(identity))
        runtime.eligibility.fill_(1)
        runtime._apply_weight_update(SimpleNamespace(net_phasic=torch.ones_like(runtime.state)))
        torch.testing.assert_close(runtime.topology.weight, .1 * identity, atol=0, rtol=0)
        torch.testing.assert_close(runtime.synapse_polarity, identity, atol=0, rtol=0)

    def test_current_sign_parent_remains_absorbing_at_zero(self):
        runtime = homeostatic(scaling_strength=0., learning_rate=.1)
        runtime.topology.apply_source_weights_(torch.zeros_like(runtime.topology.weight))
        runtime.eligibility.fill_(1)
        runtime._apply_weight_update(SimpleNamespace(net_phasic=torch.ones_like(runtime.state)))
        self.assertEqual(torch.count_nonzero(runtime.topology.weight), 0)

    def test_soft_bound_independent_equation_asymmetric_caps_and_decay(self):
        runtime = typed(rule="soft_bound", minimum_weight=-.3, maximum_weight=.5, weight_decay=.01)
        old = runtime.topology.weight.clone()
        eligibility = torch.tensor([.7, -.4, .6, -.2], dtype=old.dtype, device=old.device)
        runtime.eligibility.copy_(eligibility)
        cap = torch.where(runtime.synapse_polarity > 0, .5, .3)
        raw = .1 * eligibility
        expected = runtime.synapse_polarity * (old.abs() * .99 + raw *
            torch.where(raw >= 0, 1 - old.abs() / cap, old.abs() / cap)).clamp_min(0)
        runtime._apply_weight_update(SimpleNamespace(net_phasic=torch.ones_like(runtime.state)))
        torch.testing.assert_close(runtime.topology.weight, expected, atol=1e-16, rtol=0)

    def test_same_first_transition_then_weights_can_change_future(self):
        on = typed(); off = typed(learning_rate=0.)
        on.eligibility.fill_(1); off.eligibility.fill_(1)
        for runtime in (on, off): runtime.step(.2, rpe=runtime.state.new_ones((1, 1)))
        torch.testing.assert_close(on.state, off.state, atol=0, rtol=0)
        self.assertFalse(torch.equal(on.topology.weight, off.topology.weight))
        for runtime in (on, off): runtime.step(.2, rpe=runtime.state.new_zeros((1, 1)))
        self.assertFalse(torch.equal(on.state, off.state))

    def test_checkpoint_retains_identity_and_resumes_both_paths(self):
        for theta in (None, 0.):
            original = typed(theta=theta, rule="soft_bound")
            restored = typed(theta=theta, rule="soft_bound")
            for tick in range(9): original.step(.2, rpe=original.state.new_ones((1, 1)))
            payload = capture_runtime(original)
            restore_runtime(restored, payload)
            for tick in range(13):
                for runtime in (original, restored): runtime.step(.1, rpe=runtime.state.new_zeros((1, 1)))
            for name in ("state", "homeostatic_mean", "synapse_polarity", "eligibility"):
                torch.testing.assert_close(getattr(original, name), getattr(restored, name), atol=0, rtol=0)
            torch.testing.assert_close(original.topology.weight, restored.topology.weight, atol=0, rtol=0)

    def test_checkpoint_missing_changed_or_nan_identity_rejected_atomically(self):
        runtime = typed(); saved = capture_runtime(runtime)
        for value in (None, -runtime.synapse_polarity, runtime.synapse_polarity * float("nan")):
            bad = copy.deepcopy(saved); bad["topology"]["weight"] *= .5
            if value is None: del bad["tensors"]["synapse_polarity"]
            else: bad["tensors"]["synapse_polarity"] = value
            with self.assertRaisesRegex(ValueError, "synapse_polarity"): restore_runtime(runtime, bad)
            torch.testing.assert_close(runtime.topology.weight, saved["topology"]["weight"], atol=0, rtol=0)

    def test_no_emission_still_refreshes_changed_efficacy(self):
        runtime = typed(theta=10.)
        previous = runtime.emitted_state.clone()
        runtime.eligibility.fill_(1)
        runtime.step(.1, rpe=runtime.state.new_ones((1, 1)))
        torch.testing.assert_close(runtime.emitted_state, previous, atol=0, rtol=0)
        torch.testing.assert_close(runtime.persistent_current, runtime._propagate(runtime.emitted_state), atol=0, rtol=0)

    def test_invalid_config_and_unknown_zero_identity(self):
        for options in (dict(weight_rule="unknown"), dict(preserve_weight_sign=False),
                        dict(plasticity_updates_magnitude=False), dict(minimum_weight=0)):
            with self.assertRaises(ValueError): TypedPlasticityConfig(**options)
        base = typed(); base.topology.apply_source_weights_(torch.zeros_like(base.topology.weight))
        kwargs = dict(chemistry=base.chemistry, receptors=base.receptors, neuron_region=base.neuron_region, config=base.config)
        with self.assertRaisesRegex(ValueError, "explicit"):
            TypedDendriticMatrixRuntime(base.topology, base.compartment_dynamics, base.state, **kwargs)
        restored = TypedDendriticMatrixRuntime(base.topology, base.compartment_dynamics, base.state,
            synapse_polarity=base.synapse_polarity, **kwargs)
        self.assertTrue(torch.equal(restored.synapse_polarity, base.synapse_polarity))

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA unavailable")
    def test_cpu_cuda_and_theta_zero(self):
        for rule in ("fixed_sign", "soft_bound"):
            runtimes = [typed(rule=rule, device=device, theta=theta)
                        for device in ("cpu", "cuda") for theta in (None, 0.)]
            for tick in range(40):
                for runtime in runtimes:
                    runtime.step(.2, dendritic_drive=.1, rpe=runtime.state.new_full((1, 1), float(tick == 5)))
            for runtime in runtimes[1:]:
                torch.testing.assert_close(runtime.state.cpu(), runtimes[0].state, atol=1e-13, rtol=1e-12)
                torch.testing.assert_close(runtime.topology.weight.cpu(), runtimes[0].topology.weight, atol=1e-13, rtol=1e-12)
