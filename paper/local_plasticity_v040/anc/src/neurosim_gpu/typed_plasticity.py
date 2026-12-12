"""Experimental local learning with persistent excitatory/inhibitory identity.

Zero efficacy is distinct from deleting a structural synapse. These are reduced
rate hypotheses, not measured synaptic kinetics or a spike plasticity model.
"""
from dataclasses import dataclass
from typing import Literal

import torch

from .homeostatic_plasticity import (HomeostaticPlasticityConfig,
    HomeostaticDendriticMatrixRuntime, HomeostaticDendriticPELSRuntime)


@dataclass(frozen=True)
class TypedPlasticityConfig(HomeostaticPlasticityConfig):
    weight_rule: Literal["fixed_sign", "soft_bound"] = "fixed_sign"

    def __post_init__(self):
        super().__post_init__()
        if self.weight_rule not in ("fixed_sign", "soft_bound"):
            raise ValueError("weight_rule must be fixed_sign or soft_bound")
        if not self.preserve_weight_sign or not self.plasticity_updates_magnitude:
            raise ValueError("typed plasticity requires sign-preserving magnitude updates")
        if not self.minimum_weight < 0 < self.maximum_weight:
            raise ValueError("typed plasticity requires strictly negative/positive bounds")


class _TypedWeights:
    def __init__(self, *args, config=None, synapse_polarity=None, **kwargs):
        resolved = config or TypedPlasticityConfig()
        if not isinstance(resolved, TypedPlasticityConfig):
            raise ValueError("config must be TypedPlasticityConfig")
        super().__init__(*args, config=resolved, **kwargs)
        weight = self.topology.weight
        if synapse_polarity is None:
            if bool((weight == 0).any()):
                raise ValueError("zero weights require explicit synapse_polarity")
            polarity = weight.sign()
        else:
            polarity = torch.as_tensor(synapse_polarity, device=weight.device, dtype=weight.dtype)
        if (polarity.shape != weight.shape or not bool(torch.isfinite(polarity).all())
                or not bool(((polarity == 1) | (polarity == -1)).all())
                or bool((weight * polarity < 0).any())):
            raise ValueError("synapse_polarity must be matching +/-1, compatible with weights")
        n = self.topology.n_neurons
        positive = weight.new_zeros(n).index_add_(0, self._src, (polarity > 0).to(weight.dtype))
        negative = weight.new_zeros(n).index_add_(0, self._src, (polarity < 0).to(weight.dtype))
        if bool(((positive > 0) & (negative > 0)).any()):
            raise ValueError("all outgoing synapses must share each source's polarity")
        if bool(((weight < resolved.minimum_weight) | (weight > resolved.maximum_weight)).any()):
            raise ValueError("initial weights exceed configured bounds")
        self.synapse_polarity = polarity.detach().clone()

    def _validate_checkpoint_tensors(self, tensors):
        polarity = tensors.get("synapse_polarity")
        if (not isinstance(polarity, torch.Tensor)
                or polarity.dtype != self.synapse_polarity.dtype
                or not torch.equal(polarity.cpu(), self.synapse_polarity.cpu())):
            raise ValueError("checkpoint synapse_polarity differs from structural identity")

    def _apply_weight_update(self, signals):
        weight, config = self.topology.weight, self.config
        magnitude = weight.abs()
        increment = (config.learning_rate * signals.net_phasic.index_select(1, self._dst).mean(0)
                     * self.eligibility)
        cap = torch.where(self.synapse_polarity > 0, config.maximum_weight, -config.minimum_weight)
        if config.weight_rule == "soft_bound":
            fraction = (magnitude / cap).clamp(0, 1)
            increment = increment * torch.where(increment >= 0, 1 - fraction, fraction)
        magnitude = (magnitude * (1 - config.weight_decay) + increment).clamp_min(0)
        updated = self.synapse_polarity * torch.minimum(magnitude, cap)
        self.topology.apply_source_weights_(updated)
        return updated - weight


class TypedDendriticMatrixRuntime(_TypedWeights, HomeostaticDendriticMatrixRuntime):
    """CSR transition, local induction, typed efficacy update, optional scaling."""


class TypedDendriticPELSRuntime(_TypedWeights, HomeostaticDendriticPELSRuntime):
    """Reference delta propagation; efficacy edits always refresh current."""
