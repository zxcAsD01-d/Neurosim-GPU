"""Frozen local baseline/temporal-credit controls, accelerated CPU equations.

Numba evaluates every trajectory; selected full trajectories are independently
replayed by the public Torch reference runtimes. No GPU performance ranking.
"""
from dataclasses import replace
import hashlib
import itertools
import json
from pathlib import Path
import time

import numba
import numpy as np
import torch

from neurosim_gpu.centered_plasticity import (CenteredPlasticityConfig,
    CenteredDendriticMatrixRuntime, CenteredDendriticPELSRuntime)
from dendritic_local_plasticity_study import build as legacy_build, fixture as legacy_fixture

ROOT=Path(__file__).resolve().parents[1]
RULES=("trace","instant","covariance","positive_covariance")


def digest(data):return hashlib.sha256(data).hexdigest()


def fixture(seed, background, initial, study):
    old=legacy_fixture(seed,background,dict(study=dict(neurons=32,steps=512)))
    rng=np.random.default_rng(seed+10000)
    drive=np.zeros((study["steps"],32));dend=np.zeros_like(drive)
    sources=np.r_[np.arange(8),np.arange(24,32)]
    noise=np.zeros(16)
    for tick in range(study["steps"]):
        noise=.95*noise+np.sqrt(1-.95**2)*rng.normal(size=16)
        drive[tick,sources]=np.maximum(0,background*(1+.5*noise))
    cue=study["warmup_ticks"]+24
    drive[cue:cue+16,:8]+=rng.uniform(.35,.45,(1,8))
    drive[cue+4:cue+20,8:24]=.18
    dend[cue+4:cue+20,8:24]=rng.uniform(.25,.35,(1,16))
    initial_state=np.zeros((3,32)) if initial=="zero" else np.random.default_rng(seed+20000).uniform(0,.15,(3,32))
    return dict(src=old["src"],dst=old["dst"],weight=old["weight"],soma_drive=drive,dendritic_drive=dend,initial=initial_state)


def grid(study):
    return list(itertools.product(study["seeds"],study["backgrounds"],study["initial_states"],
        study["rules"],study["eligibility_tau_ticks"],study["delays_ticks"],study["controls"]))


def outcome_tick(seed,delay,control,study):
    if control=="none":return -1
    if control=="reversed":return study["warmup_ticks"]+8
    if control=="shuffled":
        return int(np.random.default_rng(seed+30000).integers(study["warmup_ticks"],study["steps"]))
    return study["warmup_ticks"]+48+delay


@numba.njit(cache=True)
def simulate(src,dst,initial_weight,drive,ddrive,initial,rule,tau,baseline_tau,reward_tick,learning,lr):
    steps,n=drive.shape;edges=len(src)
    weight=initial_weight.copy();s,d,a=initial.copy()
    pre=np.zeros(n);post=np.zeros(n);e=np.zeros(edges);at_reward=np.zeros(edges)
    states=np.empty((steps,3,n));concentration=np.empty(steps)
    history=np.empty((steps,2,n));c=.5;bounds=0
    rd,ra,re=np.exp(-1/4.),np.exp(-1/25.),np.exp(-1/tau)
    rt=np.exp(-1/(4. if rule==0 else baseline_tau))
    for tick in range(steps):
        current=np.zeros(n)
        for edge in range(edges):current[dst[edge]]+=weight[edge]*s[src[edge]]
        dn=rd*d+(1-rd)*np.tanh(current+ddrive[tick])
        sn=np.minimum(1.,np.maximum(0.,.7*s+.3*.8*np.tanh(.5*current+.5*dn-.3*a+drive[tick])))
        an=ra*a+(1-ra)*sn
        factor=np.minimum(1.,np.maximum(0.,dn))
        if rule==0:
            pre=rt*pre+(1-rt)*s;post=rt*post+(1-rt)*factor
        for edge in range(edges):
            source,target=src[edge],dst[edge]
            if rule==0:induction=pre[source]*factor[target]
            elif rule==1:induction=s[source]*factor[target]
            else:
                x,y=s[source]-pre[source],factor[target]-post[target]
                if rule==3:x,y=max(0.,x),max(0.,y)
                induction=x*y
            e[edge]=min(1.,max(-1.,re*e[edge]+(1-re)*min(1.,max(-1.,induction))))
        if rule!=0:
            pre=rt*pre+(1-rt)*s;post=rt*post+(1-rt)*factor
        c=max(0.,c+.1+(.8 if tick==reward_tick else 0.)-.2*c)
        if tick==reward_tick:at_reward=e.copy()
        if learning:
            for edge in range(edges):
                target=dst[edge];gate=0.
                if 8<=target<16:gate=c/(.5+c)-.5
                elif 16<=target<24:gate=-(c/(.5+c)-.5)
                sign=np.sign(weight[edge])
                magnitude=abs(weight[edge])+lr*gate*e[edge]
                if magnitude<0. or magnitude>.2:bounds+=1
                weight[edge]=sign*min(.2,max(0.,magnitude))
        s,d,a=sn,dn,an
        states[tick,0]=s;states[tick,1]=d;states[tick,2]=a
        history[tick,0]=pre;history[tick,1]=post
        concentration[tick]=c
    return states,concentration,weight,e,at_reward,history,bounds


def build_torch(arrays,row,study,device="cpu",theta=None):
    legacy=legacy_build(dict(study=dict(neurons=32,learning_rate=study["learning_rate"])),
                        arrays,"dendrite",row["tau"],row["control"]!="frozen",device=device)
    base={name:getattr(legacy.config,name) for name in legacy.config.__dataclass_fields__}
    decay=float(np.exp(-1/(4. if row["rule"]=="trace" else study["baseline_tau_ticks"])))
    base.update(pre_trace_decay=decay,post_trace_decay=decay)
    config=CenteredPlasticityConfig(**base,induction_rule=row["rule"])
    cls=CenteredDendriticMatrixRuntime if theta is None else CenteredDendriticPELSRuntime
    kwargs={} if theta is None else dict(theta=theta)
    initial=torch.as_tensor(arrays["initial"],dtype=torch.float64,device=device)
    runtime=cls(legacy.topology,legacy.compartment_dynamics,initial[0:1],
        chemistry=legacy.chemistry,receptors=legacy.receptors,neuron_region=legacy.neuron_region,config=config,**kwargs)
    runtime.dendritic_state=initial[1:2].clone();runtime.adaptation_state=initial[2:3].clone()
    return runtime


def metrics(arrays,states,weight,reward_e,study):
    source,target=arrays["src"],arrays["dst"]
    change=np.abs(weight)-np.abs(arrays["weight"])
    output={}
    for name,mask in [("cue",source<8),("control",source>=24)]:
        for receptor,post in [("d1",(target>=8)&(target<16)),("d2",(target>=16)&(target<24))]:
            selected=mask&post&(arrays["weight"]>0)
            output[name+"_"+receptor]=dict(mean_magnitude_change=float(change[selected].mean()),
                mean_absolute_change=float(np.abs(change[selected]).mean()),
                mean_reward_eligibility=float(reward_e[selected].mean()))
    output["contrast_d1"]=output["cue_d1"]["mean_magnitude_change"]-output["control_d1"]["mean_magnitude_change"]
    output["final_weight_L1_change"]=float(np.sum(np.abs(change)))
    output["tail_mean_soma"]=float(states[-64:,0].mean())
    output["tail_soma_std"]=float(states[-64:,0].std())
    output["all_finite"]=bool(np.isfinite(states).all() and np.isfinite(weight).all())
    output["sign_preserved"]=bool(np.all(weight*arrays["weight"]>=0))
    return output


def main():
    path=ROOT/"results/protocols/centered_plasticity_20261209.json"
    protocol=json.loads(path.read_text());study=protocol["study"]
    assert protocol["locked_before_run"]
    for name,sha in protocol["source_sha256"].items():assert digest((ROOT/name).read_bytes())==sha,name
    combinations=grid(study);fixtures={};rows=[];weights=[];eligibility=[];reward=[];means=[]
    data=ROOT/"data/centered_plasticity";data.mkdir(parents=True,exist_ok=True)
    states_path=data/"all_states.npy"
    states=np.lib.format.open_memmap(states_path,mode="w+",dtype=np.float64,shape=(len(combinations),study["steps"],3,32))
    start=time.perf_counter()
    for index,(seed,bg,initial,rule,tau,delay,control) in enumerate(combinations):
        key=f"seed{seed}_bg{bg:g}_{initial}"
        if key not in fixtures:fixtures[key]=fixture(seed,bg,initial,study)
        f=fixtures[key];event=outcome_tick(seed,delay,control,study)
        trace,c,w,e,at_reward,history,bounds=simulate(f["src"],f["dst"],f["weight"],f["soma_drive"],
            f["dendritic_drive"],f["initial"],RULES.index(rule),float(tau),study["baseline_tau_ticks"],
            event,control!="frozen",study["learning_rate"])
        states[index]=trace;weights.append(w);eligibility.append(e);reward.append(at_reward);means.append(history[-1])
        rows.append(dict(index=index,seed=seed,background=bg,initial=initial,rule=rule,tau=tau,delay=delay,control=control,
            fixture=key,outcome_tick=event,trace_sha256=digest(trace.tobytes()),weight_projection_events=int(bounds),
            metrics=metrics(f,trace,w,at_reward,study)))
        if (index+1)%300==0:print(f"{index+1}/{len(combinations)} trajectories",flush=True)
    states.flush();del states
    archive={"final_weights":np.array(weights),"final_eligibility":np.array(eligibility),"reward_eligibility":np.array(reward),
             "final_means":np.array(means)}
    for key,f in fixtures.items():
        for name,value in f.items():archive[key+"__"+name]=value
    output=ROOT/"results/raw/mainline/centered_plasticity_cpu.json";bundle=output.with_suffix(".npz")
    np.savez_compressed(bundle,**archive)
    # Hash in chunks rather than copying the complete 1.77 GB state file.
    h=hashlib.sha256()
    with states_path.open("rb") as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    output.write_text(json.dumps(dict(protocol=protocol,protocol_sha256=digest(path.read_bytes()),
        source_sha256=protocol["source_sha256"],states_file=states_path.relative_to(ROOT).as_posix(),
        states_sha256=h.hexdigest(),archive_file=bundle.relative_to(ROOT).as_posix(),archive_sha256=digest(bundle.read_bytes()),
        environment=dict(backend="numba independent CPU equation implementation",numpy=np.__version__,numba=numba.__version__,torch=torch.__version__),
        elapsed_seconds=time.perf_counter()-start,runs=rows,
        scope="synthetic rate/local-credit hypotheses; no biological fit, task accuracy, convergence guarantee, or GPU speed claim"),indent=2,allow_nan=False)+"\n")
    print(f"saved {len(rows)} trajectories / {len(rows)*study['steps']} ticks in {time.perf_counter()-start:.1f}s")


if __name__=="__main__":main()
