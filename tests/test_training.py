from __future__ import annotations

import unittest

import torch

from neurosim_gpu import (
    DendriticDynamics,
    DendriticTrainer,
    DendriticTrainingConfig,
    Dynamics,
    DendriticMatrixRuntime,
    random_topology,
)


class DendriticTrainingTests(unittest.TestCase):
    def make(self, *, train_dynamics: bool = True):
        dtype = torch.float64
        graph = random_topology(10, 32, device="cpu", dtype=dtype, seed=9)
        soma = Dynamics(
            torch.full((10,), 0.72, dtype=dtype),
            torch.full((10,), 0.8, dtype=dtype),
        )
        model = DendriticDynamics.from_time_constants(
            soma,
            dt=1.0,
            tau_dendrite=4.0,
            tau_adaptation=20.0,
            coupling=0.5,
            adaptation_strength=0.2,
        )
        config = DendriticTrainingConfig(
            train_dynamics=train_dynamics,
            learning_rate=0.02,
            target_rate=0.15,
            weight_l1=1e-4,
            gradient_clip_norm=2.0,
        )
        initial = torch.zeros(2, 10, dtype=dtype)
        return graph, model, initial, config

    def test_rollout_and_loss_are_differentiable(self):
        graph, model, initial, config = self.make()
        trainer = DendriticTrainer(graph, model, initial, config)
        drive = torch.full((6, 2, 10), 0.2, dtype=initial.dtype)
        targets = torch.full_like(drive, 0.12)
        states, dendrites, adaptations = trainer.rollout(drive, steps=6)
        terms = trainer.loss(states, dendrites, adaptations, targets)
        terms["total"].backward()
        self.assertTrue(bool(torch.isfinite(terms["total"])))
        self.assertIsNotNone(trainer.weight.grad)
        self.assertGreater(float(trainer.weight.grad.abs().sum()), 0.0)
        self.assertEqual(states.shape, drive.shape)

    def test_training_step_updates_weights_and_preserves_sign(self):
        graph, model, initial, config = self.make(train_dynamics=False)
        trainer = DendriticTrainer(graph, model, initial, config)
        drive = torch.full((8, 2, 10), 0.25, dtype=initial.dtype)
        targets = torch.full_like(drive, 0.25)
        before = trainer.weight.detach().clone()
        history = trainer.fit(drive, targets, epochs=4)
        self.assertEqual(len(history), 4)
        self.assertTrue(all(torch.isfinite(torch.tensor(row["total"])) for row in history))
        self.assertGreater(float((trainer.weight.detach() - before).abs().sum()), 0.0)
        nonzero = before != 0
        self.assertTrue(bool((torch.sign(trainer.weight.detach()[nonzero]) == torch.sign(before[nonzero])).all()))
        self.assertTrue(bool((trainer.weight.detach() >= config.weight_min).all()))
        self.assertTrue(bool((trainer.weight.detach() <= config.weight_max).all()))

    def test_scalar_drives_use_target_horizon(self):
        graph, model, initial, config = self.make()
        trainer = DendriticTrainer(graph, model, initial, config)
        targets = torch.full((5, 2, 10), 0.1, dtype=initial.dtype)
        states, _, _ = trainer.rollout(0.2, dendritic_drive=0.1, steps=5)
        self.assertEqual(states.shape, targets.shape)
        row = trainer.train_step(0.2, targets, dendritic_drive=0.1)
        self.assertEqual(trainer.step_index, 1)
        self.assertTrue(torch.isfinite(torch.tensor(row["total"])))

    def test_constrained_dynamics_stay_in_valid_ranges(self):
        graph, model, initial, config = self.make()
        trainer = DendriticTrainer(graph, model, initial, config)
        for _ in range(3):
            trainer.train_step(0.3, torch.full((4, 2, 10), 0.1, dtype=initial.dtype))
        current = trainer.constrained_dynamics()
        self.assertTrue(bool(((current.soma.alpha >= 0) & (current.soma.alpha < 1)).all()))
        self.assertTrue(bool(((current.dendrite_decay >= 0) & (current.dendrite_decay < 1)).all()))
        self.assertTrue(bool(((current.adaptation_decay >= 0) & (current.adaptation_decay < 1)).all()))
        self.assertTrue(bool(((current.coupling >= 0) & (current.coupling <= 1)).all()))
        self.assertTrue(bool((current.adaptation_strength >= 0).all()))

    def test_fixed_dynamics_are_detached_from_external_gradients(self):
        graph, model, initial, config = self.make(train_dynamics=False)
        model = DendriticDynamics.from_time_constants(
            Dynamics(model.soma.alpha.clone().requires_grad_(),
                     model.soma.gain.clone().requires_grad_()),
            dt=1.0, tau_dendrite=4.0, tau_adaptation=20.0,
            coupling=0.5, adaptation_strength=0.2,
        )
        trainer = DendriticTrainer(graph, model, initial, config)
        fixed = trainer.constrained_dynamics()
        self.assertFalse(fixed.soma.alpha.requires_grad)
        self.assertFalse(fixed.soma.gain.requires_grad)
        self.assertFalse(fixed.coupling.requires_grad)

    def test_sign_preserving_bounds_must_include_zero(self):
        graph, model, initial, _ = self.make()
        with self.assertRaisesRegex(ValueError, "include zero"):
            DendriticTrainer(
                graph, model, initial,
                DendriticTrainingConfig(weight_min=0.1, weight_max=1.0),
            )

    def test_target_horizon_and_finiteness_are_checked(self):
        graph, model, initial, config = self.make()
        trainer = DendriticTrainer(graph, model, initial, config)
        with self.assertRaisesRegex(ValueError, "sequence input"):
            trainer.train_step(
                torch.zeros(2, 2, 10, dtype=initial.dtype),
                torch.zeros(3, 2, 10, dtype=initial.dtype),
            )
        with self.assertRaisesRegex(ValueError, "finite"):
            trainer.train_step(0.2, torch.full((2, 2, 10), float("nan"), dtype=initial.dtype))

    def test_isolated_neuron_training_has_no_empty_synapse_nan(self):
        from neurosim_gpu import SparseTopology
        _, model, initial, config = self.make()
        indices = torch.empty(0, dtype=torch.long)
        graph = SparseTopology.from_edges(10, indices, indices, torch.empty(0, dtype=initial.dtype))
        trainer = DendriticTrainer(graph, model, initial, config)
        before = trainer.raw_gain.detach().clone()
        row = trainer.train_step(0.2, torch.full((8, 2, 10), 0.15, dtype=initial.dtype))
        self.assertEqual(row["weight_l1"], 0.0)
        self.assertEqual(row["weight_l2"], 0.0)
        self.assertTrue(all(torch.isfinite(torch.tensor(value)) for value in row.values()))
        self.assertFalse(torch.equal(before, trainer.raw_gain.detach()))

    def test_latent_observations_have_explicit_weights_and_gradients(self):
        from dataclasses import replace
        graph, model, initial, config = self.make()
        config = replace(config, dendritic_loss_weight=2.0, adaptation_loss_weight=3.0)
        trainer = DendriticTrainer(graph, model, initial, config)
        traces = trainer.rollout(0.2, dendritic_drive=0.1, steps=6)
        targets = [trace.detach().clone() for trace in traces]
        targets[1] += 0.1
        targets[2] += 0.2
        terms = trainer.loss(*traces, targets[0], dendritic_targets=targets[1], adaptation_targets=targets[2])
        self.assertAlmostEqual(float(terms["dendritic_task"].detach()), 0.01)
        self.assertAlmostEqual(float(terms["adaptation_task"].detach()), 0.04)
        expected = (terms["task"] + 2 * terms["dendritic_task"] + 3 * terms["adaptation_task"]
                    + config.homeostatic_loss_weight * terms["homeostatic"]
                    + config.adaptation_smoothness_weight * terms["adaptation_smoothness"]
                    + config.dendritic_smoothness_weight * terms["dendritic_smoothness"]
                    + config.weight_l1 * terms["weight_l1"] + config.weight_l2 * terms["weight_l2"])
        torch.testing.assert_close(terms["total"], expected)
        latent_loss = 2 * terms["dendritic_task"] + 3 * terms["adaptation_task"]
        latent_loss.backward()
        for name in ("raw_dendrite_decay", "raw_adaptation_decay"):
            grad = getattr(trainer, name).grad
            self.assertIsNotNone(grad)
            self.assertGreater(float(grad.abs().sum()), 0.0)
        history = trainer.fit(0.2, targets[0], 0.1, epochs=2, dendritic_targets=targets[1], adaptation_targets=targets[2])
        self.assertEqual(len(history), 2)

    def test_positive_latent_weight_requires_a_valid_observation(self):
        from dataclasses import replace
        graph, model, initial, config = self.make()
        trainer = DendriticTrainer(graph, model, initial, replace(config, dendritic_loss_weight=1.0))
        traces = trainer.rollout(0.2, steps=4)
        targets = traces[0].detach()
        with self.assertRaisesRegex(ValueError, "dendritic_targets required"):
            trainer.loss(*traces, targets)
        with self.assertRaisesRegex(ValueError, "same shape"):
            trainer.loss(*traces, targets, dendritic_targets=targets[:1])
        with self.assertRaisesRegex(ValueError, "finite"):
            trainer.loss(*traces, targets, dendritic_targets=torch.full_like(targets, float("nan")))
        with self.assertRaisesRegex(ValueError, "dtype"):
            trainer.loss(*traces, targets, dendritic_targets=targets.float())

    def test_latent_loss_coefficients_are_checked(self):
        for name in ("dendritic_loss_weight", "adaptation_loss_weight"):
            for value in (-1.0, float("nan"), float("inf")):
                with self.subTest(name=name, value=value), self.assertRaises(ValueError):
                    DendriticTrainingConfig(**{name: value})


if __name__ == "__main__":
    unittest.main()
