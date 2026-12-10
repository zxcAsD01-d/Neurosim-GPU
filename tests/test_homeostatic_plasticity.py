"""Local scaling equation, causal ordering, checkpoint and persistent current."""
import copy
import math
import unittest

import torch

from neurosim_gpu import SparseTopology,capture_runtime,restore_runtime
from neurosim_gpu.homeostatic_plasticity import (HomeostaticPlasticityConfig,
    HomeostaticDendriticMatrixRuntime,HomeostaticDendriticPELSRuntime)
from test_centered_plasticity import centered


def homeostatic(*,device="cpu",theta=None,scaling_strength=.1,learning_rate=0.,batch=1,**options):
    reference=centered("covariance",device=device,learning_rate=learning_rate)
    config={name:getattr(reference.config,name) for name in reference.config.__dataclass_fields__}
    config.update(scaling_strength=scaling_strength,**options)
    cls=HomeostaticDendriticMatrixRuntime if theta is None else HomeostaticDendriticPELSRuntime
    return cls(reference.topology,reference.compartment_dynamics,reference.state.expand(batch,-1),
        chemistry=reference.chemistry,receptors=reference.receptors,neuron_region=reference.neuron_region,
        config=HomeostaticPlasticityConfig(**config),**({} if theta is None else dict(theta=theta)))


class HomeostaticTests(unittest.TestCase):
    def test_disabled_scaling_exact_parent_weights_and_states(self):
        original=centered("covariance",learning_rate=.1)
        new=homeostatic(scaling_strength=0.,learning_rate=.1)
        for tick in range(25):
            for runtime in (original,new):runtime.step(.2,dendritic_drive=.1,rpe=runtime.state.new_full((1,1),float(tick==5)))
            for name in ("state","dendritic_state","adaptation_state","eligibility","pre_trace","post_trace"):
                torch.testing.assert_close(getattr(original,name),getattr(new,name),atol=0,rtol=0)
            torch.testing.assert_close(original.topology.weight,new.topology.weight,atol=0,rtol=0)

    def test_mean_and_scale_independent_equation_and_stats(self):
        runtime=homeostatic(homeostatic_decay=.5,target_activity=.8,maximum_log_scale=.1)
        previous_mean=runtime.homeostatic_mean.clone();old=runtime.topology.weight.clone()
        _,stats=runtime.step(.2,rpe=runtime.state.new_zeros((1,1)),collect_stats=True)
        expected_mean=.5*previous_mean+.5*runtime.state
        expected_log=(.1*(.8-expected_mean[0])).clamp(-.1,.1)
        expected=torch.where(old>0,old*expected_log.exp()[runtime.topology.dst],old)
        torch.testing.assert_close(runtime.homeostatic_mean,expected_mean,atol=0,rtol=0)
        torch.testing.assert_close(runtime.topology.weight,expected,atol=1e-16,rtol=0)
        self.assertTrue(stats.homeostasis_applied)
        self.assertAlmostEqual(stats.weight_delta_maximum,float((expected-old).abs().max()),places=15)
        self.assertAlmostEqual(stats.homeostatic_delta_maximum,stats.weight_delta_maximum,places=15)

    def test_scaling_applies_after_neural_transition(self):
        on=homeostatic();off=homeostatic(scaling_strength=0.)
        for runtime in (on,off):runtime.step(.2,rpe=runtime.state.new_zeros((1,1)))
        torch.testing.assert_close(on.state,off.state,atol=0,rtol=0)
        self.assertFalse(torch.equal(on.topology.weight,off.topology.weight))
        for runtime in (on,off):runtime.step(.2,rpe=runtime.state.new_zeros((1,1)))
        self.assertFalse(torch.equal(on.state,off.state))

    def test_negative_edges_unchanged_and_positive_ratios_preserved_before_bounds(self):
        template=homeostatic(target_activity=.8,maximum_log_scale=.1)
        graph=SparseTopology.from_edges(4,torch.tensor([0,0,1,2,0]),torch.tensor([1,2,3,3,3]),
            torch.tensor([.12,.10,-.08,.09,.045],dtype=torch.float64))
        runtime=HomeostaticDendriticMatrixRuntime(graph,template.compartment_dynamics,template.state,
            chemistry=template.chemistry,receptors=template.receptors,neuron_region=template.neuron_region,config=template.config)
        old=runtime.topology.weight.clone()
        for _ in range(10):runtime.step(.1,rpe=runtime.state.new_zeros((1,1)))
        negative=old<0
        torch.testing.assert_close(runtime.topology.weight[negative],old[negative],atol=0,rtol=0)
        shared=(graph.dst==3)&(old>0)
        ratios=runtime.topology.weight[shared]/old[shared]
        torch.testing.assert_close(ratios[0],ratios[1],atol=1e-15,rtol=0)
        self.assertTrue(bool((runtime.topology.weight[old>0]>old[old>0]).all()))

    def test_maximum_log_step_and_projection(self):
        runtime=homeostatic(scaling_strength=100.,target_activity=1.,maximum_log_scale=.01,maximum_weight=.121)
        old=runtime.topology.weight.clone()
        runtime.step(.1,rpe=runtime.state.new_zeros((1,1)))
        expected=torch.where(old>0,(old*math.exp(.01)).clamp_max(.121),old)
        torch.testing.assert_close(runtime.topology.weight,expected,atol=1e-16,rtol=0)

    def test_checkpoint_replays_mean_and_weights(self):
        for theta in (None,0.):
            original=homeostatic(theta=theta,learning_rate=.1)
            restored=homeostatic(theta=theta,learning_rate=.1)
            for _ in range(12):original.step(.2,rpe=original.state.new_zeros((1,1)))
            payload=capture_runtime(original);self.assertIn("homeostatic_mean",payload["tensors"])
            restore_runtime(restored,payload)
            for tick in range(20):
                for runtime in (original,restored):runtime.step(.2,dendritic_drive=.1,rpe=runtime.state.new_full((1,1),float(tick==3)))
            for name in ("state","homeostatic_mean","eligibility"):
                torch.testing.assert_close(getattr(original,name),getattr(restored,name),atol=0,rtol=0)
            torch.testing.assert_close(original.topology.weight,restored.topology.weight,atol=0,rtol=0)

    def test_missing_or_nonfinite_checkpoint_mean_rejected_before_mutation(self):
        runtime=homeostatic();saved=capture_runtime(runtime)
        for bad in (None,float("nan"),1.1):
            payload=copy.deepcopy(saved)
            payload["topology"]["weight"]*=.5
            if bad is None:del payload["tensors"]["homeostatic_mean"]
            else:payload["tensors"]["homeostatic_mean"].fill_(bad)
            with self.assertRaises(ValueError):restore_runtime(runtime,payload)
            torch.testing.assert_close(runtime.topology.weight,saved["topology"]["weight"],atol=0,rtol=0)
            torch.testing.assert_close(runtime.homeostatic_mean,saved["tensors"]["homeostatic_mean"],atol=0,rtol=0)

    def test_no_emission_scaling_refreshes_persistent_current(self):
        runtime=homeostatic(theta=10.)
        old_emitted=runtime.emitted_state.clone()
        runtime.step(.1,rpe=runtime.state.new_zeros((1,1)))
        torch.testing.assert_close(runtime.emitted_state,old_emitted,atol=0,rtol=0)
        torch.testing.assert_close(runtime.persistent_current,runtime._propagate(runtime.emitted_state),atol=0,rtol=0)

    def test_invalid_inputs_do_not_change_mean(self):
        runtime=homeostatic();old=capture_runtime(runtime)
        with self.assertRaises(ValueError):runtime.step(float("nan"),rpe=runtime.state.new_zeros((1,1)))
        new=capture_runtime(runtime)
        for name in old["tensors"]:torch.testing.assert_close(old["tensors"][name],new["tensors"][name],atol=0,rtol=0)

    def test_scaling_shared_batch_requires_one(self):
        with self.assertRaises(ValueError):homeostatic(batch=2)
        homeostatic(batch=2,scaling_strength=0.)

    def test_invalid_config(self):
        for options in [dict(target_activity=0.),dict(scaling_strength=-.1),dict(maximum_log_scale=2.),dict(homeostatic_decay=1.1)]:
            with self.assertRaises(ValueError):HomeostaticPlasticityConfig(**options)

    @unittest.skipUnless(torch.cuda.is_available(),"CUDA unavailable")
    def test_cpu_cuda_matrix_and_theta_zero(self):
        runtimes=[homeostatic(device=device,theta=theta,learning_rate=.1) for device in ("cpu","cuda") for theta in (None,0.)]
        for tick in range(35):
            for runtime in runtimes:runtime.step(.2,dendritic_drive=.1,rpe=runtime.state.new_full((1,1),float(tick==5)))
        for runtime in runtimes[1:]:
            for name in ("state","homeostatic_mean","eligibility"):
                torch.testing.assert_close(getattr(runtime,name).cpu(),getattr(runtimes[0],name),atol=1e-13,rtol=1e-12)
            torch.testing.assert_close(runtime.topology.weight.cpu(),runtimes[0].topology.weight,atol=1e-13,rtol=1e-12)


if __name__=="__main__":unittest.main()
