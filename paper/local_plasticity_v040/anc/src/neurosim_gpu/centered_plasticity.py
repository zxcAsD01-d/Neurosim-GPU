"""Local activity-baseline ablations for the compartmental rate surrogate.

These are explicit hypotheses, not a dopamine critic, spike STDP or calcium
model. Baselines are causal per-neuron means stored in pre_trace/post_trace,
so the existing generic checkpoint captures every state of these subclasses.
"""
from dataclasses import dataclass
from typing import Literal

import torch

from .dendritic_plasticity import (DendriticPlasticityConfig,
    DendriticDopamineMatrixRuntime, DendriticDopaminePELSRuntime)


@dataclass(frozen=True)
class CenteredPlasticityConfig(DendriticPlasticityConfig):
    induction_rule: Literal["trace", "instant", "covariance", "positive_covariance"] = "trace"

    def __post_init__(self):
        super().__post_init__()
        if self.induction_rule not in ("trace","instant","covariance","positive_covariance"):
            raise ValueError("unknown induction_rule")
        if self.induction_rule != "trace" and self.depression_scale != 0:
            raise ValueError("non-trace hypotheses require depression_scale=0; signed covariance can still induce depression")


class _CenteredInduction:
    def __init__(self, *args, config=None, **kwargs):
        resolved = config or CenteredPlasticityConfig()
        if not isinstance(resolved, CenteredPlasticityConfig):
            raise ValueError("config must be CenteredPlasticityConfig")
        super().__init__(*args, config=resolved, **kwargs)

    def _update_eligibility(self, previous_state, post_factor):
        config = self.config
        if config.induction_rule == "trace":
            return super()._update_eligibility(previous_state, post_factor)
        if not config.track_eligibility:
            return
        pre, post = previous_state, post_factor
        if config.induction_rule != "instant":
            # Center on t-history before observing the t->t+1 transition.
            pre = previous_state - self.pre_trace
            post = post_factor - self.post_trace
            if config.induction_rule == "positive_covariance":
                pre, post = pre.clamp_min(0), post.clamp_min(0)
        local = config.potentiation_scale * (pre.index_select(1,self._src)
                    * post.index_select(1,self._dst)).mean(dim=0)
        self.eligibility = (config.eligibility_decay * self.eligibility
            + (1-config.eligibility_decay) * local.clamp(-1,1)).clamp(-1,1)
        # For instant/covariance hypotheses these fields are running means,
        # not the fast pair traces of the unchanged legacy trace rule.
        self.pre_trace = config.pre_trace_decay*self.pre_trace + (1-config.pre_trace_decay)*previous_state
        self.post_trace = config.post_trace_decay*self.post_trace + (1-config.post_trace_decay)*post_factor


class CenteredDendriticMatrixRuntime(_CenteredInduction, DendriticDopamineMatrixRuntime):
    """Reference CSR and sign-preserving updates, online shared B=1."""


class CenteredDendriticPELSRuntime(_CenteredInduction, DendriticDopaminePELSRuntime):
    """Reference delta current with mandatory refresh after weight updates."""
