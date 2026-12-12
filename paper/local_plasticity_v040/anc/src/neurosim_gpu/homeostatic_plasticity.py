"""Slow local excitatory synaptic scaling after three-factor plasticity.

This reduced rate hypothesis scales all positive incoming weights by a common
postsynaptic factor. It does not encode a teacher, reward critic, target task
loss, physical time constant or experimentally measured scaling kinetics.
"""
from dataclasses import dataclass
import math

import torch

from .centered_plasticity import (CenteredPlasticityConfig,
    CenteredDendriticMatrixRuntime, CenteredDendriticPELSRuntime)
from .neurochem import DopamineStepStats


@dataclass(frozen=True)
class HomeostaticPlasticityConfig(CenteredPlasticityConfig):
    homeostatic_decay: float = math.exp(-1/256.)
    target_activity: float = .04
    scaling_strength: float = 0.
    maximum_log_scale: float = .002

    def __post_init__(self):
        super().__post_init__()
        values=(self.homeostatic_decay,self.target_activity,self.scaling_strength,self.maximum_log_scale)
        if not all(math.isfinite(value) for value in values):
            raise ValueError("homeostatic configuration must be finite")
        if not 0<=self.homeostatic_decay<=1 or not 0<self.target_activity<=1:
            raise ValueError("homeostatic decay must be in [0,1], target in (0,1]")
        if self.scaling_strength<0 or not 0<self.maximum_log_scale<=1:
            raise ValueError("scaling strength must be nonnegative, max log step in (0,1]")
        if self.scaling_strength>0 and not self.minimum_weight<=0<self.maximum_weight:
            raise ValueError("active excitatory scaling requires weight bounds containing zero and positive weights")


@dataclass(frozen=True)
class HomeostaticStepStats(DopamineStepStats):
    homeostasis_applied: bool
    homeostatic_delta_maximum: float


class _HomeostaticScaling:
    def __init__(self,*args,config=None,**kwargs):
        resolved=config or HomeostaticPlasticityConfig()
        if not isinstance(resolved,HomeostaticPlasticityConfig):
            raise ValueError("config must be HomeostaticPlasticityConfig")
        super().__init__(*args,config=resolved,**kwargs)
        if resolved.scaling_strength>0 and self.state.shape[0]!=1:
            raise ValueError("shared online homeostatic scaling requires batch=1")
        self.homeostatic_mean=self.state.clone()

    @torch.no_grad()
    def step(self,*args,collect_stats=False,**kwargs):
        original=self.topology.weight.clone() if collect_stats else None
        result=super().step(*args,collect_stats=collect_stats,**kwargs)
        config=self.config
        self.homeostatic_mean=(config.homeostatic_decay*self.homeostatic_mean
            +(1-config.homeostatic_decay)*self.state)
        component_max=0.
        applied=config.scaling_strength>0
        if applied:
            before=self.topology.weight
            log_scale=(config.scaling_strength*(config.target_activity-self.homeostatic_mean[0])).clamp(
                -config.maximum_log_scale,config.maximum_log_scale)
            factor=log_scale.exp().index_select(0,self._dst)
            positive=(before*factor).clamp(min=max(0.,config.minimum_weight),max=config.maximum_weight)
            updated=torch.where(before>0,positive,before)
            if collect_stats and before.numel():component_max=float((updated-before).abs().max())
            self.topology.apply_source_weights_(updated)
            self._resynchronize_weights()
        if not collect_stats:return result
        state,stats=result
        values={name:getattr(stats,name) for name in DopamineStepStats.__dataclass_fields__}
        values["weight_delta_maximum"]=float((self.topology.weight-original).abs().max()) if original.numel() else 0.
        return state,HomeostaticStepStats(**values,homeostasis_applied=applied,homeostatic_delta_maximum=component_max)


class HomeostaticDendriticMatrixRuntime(_HomeostaticScaling,CenteredDendriticMatrixRuntime):
    """Reference CSR; neural transition, local reward update, then scaling."""


class HomeostaticDendriticPELSRuntime(_HomeostaticScaling,CenteredDendriticPELSRuntime):
    """Refresh persistent current after both reward and scaling mutations."""
