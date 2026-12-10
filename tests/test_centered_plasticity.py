"""Causal baseline equations, signed induction and replay ownership."""
import copy
import unittest

import torch

from neurosim_gpu import capture_runtime,restore_runtime
from neurosim_gpu.centered_plasticity import CenteredPlasticityConfig,CenteredDendriticMatrixRuntime,CenteredDendriticPELSRuntime
from test_dendritic_plasticity import make_runtime


def centered(rule,theta=None,device="cpu",**options):
    defaults=dict(learning_rate=.1,depression_scale=0.,pre_trace_decay=.8,post_trace_decay=.9,eligibility_decay=.7)
    defaults.update(options)
    legacy=make_runtime(device=device,**defaults)
    kwargs=dict(config=CenteredPlasticityConfig(**{name:getattr(legacy.config,name) for name in legacy.config.__dataclass_fields__},induction_rule=rule),
        chemistry=legacy.chemistry,receptors=legacy.receptors,neuron_region=legacy.neuron_region)
    cls=CenteredDendriticMatrixRuntime if theta is None else CenteredDendriticPELSRuntime
    if theta is not None:kwargs["theta"]=theta
    return cls(legacy.topology,legacy.compartment_dynamics,legacy.state,**kwargs)


class CenteredPlasticityTests(unittest.TestCase):
    def test_old_trace_rule_bitwise_identical(self):
        legacy=make_runtime(pre_trace_decay=.8,post_trace_decay=.9,eligibility_decay=.7)
        new=centered("trace")
        for tick in range(25):
            outcome=torch.tensor([[float(tick==8)]],dtype=torch.float64)
            for runtime in (legacy,new):runtime.step(.2,dendritic_drive=.1,rpe=outcome)
            for name in ("state","dendritic_state","adaptation_state","pre_trace","post_trace","eligibility"):
                torch.testing.assert_close(getattr(legacy,name),getattr(new,name),atol=0,rtol=0)
            torch.testing.assert_close(legacy.topology.weight,new.topology.weight,atol=0,rtol=0)

    def test_lagged_centering_and_signed_equation(self):
        runtime=centered("covariance")
        runtime.pre_trace.fill_(.5);runtime.post_trace.fill_(.4);runtime.eligibility.zero_()
        previous=torch.tensor([[.2,.8,.3,.1]],dtype=torch.float64)
        post=torch.tensor([[.7,.1,.6,.3]],dtype=torch.float64)
        expected=.3*((previous-.5)[:,runtime._src]*(post-.4)[:,runtime._dst]).mean(0)
        runtime._update_eligibility(previous,post)
        torch.testing.assert_close(runtime.eligibility,expected,atol=1e-16,rtol=0)
        torch.testing.assert_close(runtime.pre_trace,.8*torch.full_like(previous,.5)+.2*previous)
        torch.testing.assert_close(runtime.post_trace,.9*torch.full_like(post,.4)+.1*post)
        self.assertTrue(bool((runtime.eligibility<0).any()))

    def test_stationary_centered_activity_decays_old_eligibility(self):
        runtime=centered("covariance")
        previous=torch.full_like(runtime.state,.3);post=torch.full_like(runtime.state,.2)
        runtime.pre_trace=previous.clone();runtime.post_trace=post.clone();runtime.eligibility.fill_(.4)
        runtime._update_eligibility(previous,post)
        torch.testing.assert_close(runtime.eligibility,torch.full_like(runtime.eligibility,.28),atol=1e-16,rtol=0)

    def test_rectification_removes_negative_deviation_pair(self):
        signed=centered("covariance");positive=centered("positive_covariance")
        for runtime in (signed,positive):
            runtime.pre_trace.fill_(.8);runtime.post_trace.fill_(.8)
            runtime._update_eligibility(torch.full_like(runtime.state,.2),torch.full_like(runtime.state,.2))
        self.assertTrue(bool((signed.eligibility>0).all()))
        self.assertTrue(bool((positive.eligibility==0).all()))

    def test_checkpoint_all_rules_exact_future(self):
        for rule in ("trace","instant","covariance","positive_covariance"):
            original=centered(rule,theta=0.);restored=centered(rule,theta=0.)
            for _ in range(12):original.step(.2,dendritic_drive=.3,rpe=torch.zeros(1,1,dtype=torch.float64))
            payload=capture_runtime(original);restore_runtime(restored,payload)
            for tick in range(15):
                for runtime in (original,restored):runtime.step(.1,dendritic_drive=.2,rpe=torch.full((1,1),float(tick==1),dtype=torch.float64))
            for name in ("state","dendritic_state","adaptation_state","pre_trace","post_trace","eligibility","persistent_current"):
                torch.testing.assert_close(getattr(original,name),getattr(restored,name),atol=0,rtol=0)
            torch.testing.assert_close(original.topology.weight,restored.topology.weight,atol=0,rtol=0)

    def test_invalid_input_does_not_mutate_baselines_or_weights(self):
        runtime=centered("covariance");before=capture_runtime(runtime)
        with self.assertRaises(ValueError):runtime.step(float('nan'),rpe=torch.zeros(1,1,dtype=torch.float64))
        after=capture_runtime(runtime)
        for name,value in before["tensors"].items():torch.testing.assert_close(value,after["tensors"][name],atol=0,rtol=0)
        torch.testing.assert_close(before["topology"]["weight"],after["topology"]["weight"])

    def test_rule_rejection(self):
        for options in [dict(induction_rule="unknown"),dict(induction_rule="covariance",depression_scale=1.)]:
            with self.assertRaises(ValueError):CenteredPlasticityConfig(**options)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cpu_cuda_and_theta_zero(self):
        for rule in ("covariance","positive_covariance"):
            runtimes=[centered(rule),centered(rule,theta=0.),centered(rule,device="cuda"),centered(rule,theta=0.,device="cuda")]
            for tick in range(30):
                for runtime in runtimes:runtime.step(.1,dendritic_drive=.2,rpe=runtime.state.new_full((1,1),float(tick==7)))
            for runtime in runtimes[1:]:
                for name in ("state","dendritic_state","adaptation_state","eligibility"):
                    torch.testing.assert_close(getattr(runtime,name).cpu(),getattr(runtimes[0],name),atol=1e-13,rtol=1e-12)
                torch.testing.assert_close(runtime.topology.weight.cpu(),runtimes[0].topology.weight,atol=1e-13,rtol=1e-12)


if __name__=="__main__":unittest.main()
