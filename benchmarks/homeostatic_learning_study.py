"""Repeated acquisition/reversal/retention with local excitatory scaling.

CPU Numba equations; all state trajectories retained locally. Frozen-input
probes reset dynamic states and measure weight-dependent responses only.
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

from neurosim_gpu.homeostatic_plasticity import (HomeostaticPlasticityConfig,
    HomeostaticDendriticMatrixRuntime,HomeostaticDendriticPELSRuntime)
from centered_plasticity_study import build_torch as build_centered
from dendritic_local_plasticity_study import fixture as original_fixture

ROOT=Path(__file__).resolve().parents[1]
RULES=("trace","covariance","positive_covariance")


def digest(data):return hashlib.sha256(data).hexdigest()


def fixture(seed,background,study):
    old=original_fixture(seed,background,dict(study=dict(neurons=32,steps=512)))
    steps=study["steps"];drive=np.zeros((steps,32));dend=np.zeros_like(drive)
    rng=np.random.default_rng(seed+40000);noise=np.zeros(16);sources=np.r_[np.arange(8),np.arange(24,32)]
    for tick in range(steps):
        noise=.95*noise+np.sqrt(1-.95**2)*rng.normal(size=16)
        drive[tick,sources]=np.maximum(0,background*(1+.5*noise))
    outcomes={"learning":np.zeros(steps),"none":np.zeros(steps),"shuffled":np.zeros(steps),"frozen":np.zeros(steps)}
    phase_ends=[study["warmup_ticks"]];start=study["warmup_ticks"]
    for phase,count in enumerate(study["phase_episodes"]):
        phase_rewards=[]
        for episode in range(count):
            left=start+episode*study["episode_ticks"]
            if phase<3:
                group=episode%2
                drive[left+16:left+32,group*4:(group+1)*4]+=.4
                if phase<2:
                    drive[left+20:left+36,8:24]=.18
                    dend[left+20:left+36,8:24]=.3
            reward=(1. if episode%2==0 else -1.)*(1. if phase==0 else -1.) if phase<2 else 0.
            phase_rewards.append(reward)
            outcomes["learning"][left+64]=reward
            outcomes["frozen"][left+64]=reward
        shuffled=np.random.default_rng(seed+50000+phase).permutation(phase_rewards)
        for episode,value in enumerate(shuffled):outcomes["shuffled"][start+episode*study["episode_ticks"]+64]=value
        start+=count*study["episode_ticks"];phase_ends.append(start)
    assert start==steps
    return dict(src=old["src"],dst=old["dst"],weight=old["weight"],soma_drive=drive,
        dendritic_drive=dend,initial=np.zeros((3,32)),phase_ends=np.array(phase_ends),
        **{"outcome_"+name:value for name,value in outcomes.items()})


def grid(study):
    return list(itertools.product(study["seeds"],study["backgrounds"],study["rules"],study["scaling_strengths"],study["controls"]))


@numba.njit(cache=True)
def simulate(src,dst,w0,drive,ddrive,outcome,phase_ends,rule,strength,control,lr,target,tau_mean,max_log,warmup):
    steps,n=drive.shape;edges=len(src)
    w=w0.copy();s=np.zeros(n);d=np.zeros(n);a=np.zeros(n);q=np.zeros(n)
    pre=np.zeros(n);post=np.zeros(n);e=np.zeros(edges);c=.5
    states=np.empty((steps,3,n));snapshots=np.empty((len(phase_ends),edges))
    means=np.empty((len(phase_ends),n));snapshot_traces=np.empty((len(phase_ends),2,n))
    snapshot_e=np.empty((len(phase_ends),edges));snapshot_c=np.empty(len(phase_ends))
    # Per phase: mean activity, squared target error, saturated-soma fraction.
    moments=np.zeros((4,3));counts=np.zeros(4,dtype=np.int64)
    projections=np.zeros(2,dtype=np.int64);snapshot=0
    rd,ra,re,rq=np.exp(-1/4.),np.exp(-1/25.),np.exp(-1/32.),np.exp(-1/tau_mean)
    rt=np.exp(-1/(4. if rule==0 else 64.))
    for tick in range(steps):
        current=np.zeros(n)
        for edge in range(edges):current[dst[edge]]+=w[edge]*s[src[edge]]
        dn=rd*d+(1-rd)*np.tanh(current+ddrive[tick])
        sn=np.minimum(1.,np.maximum(0.,.7*s+.24*np.tanh(.5*current+.5*dn-.3*a+drive[tick])))
        an=ra*a+(1-ra)*sn;factor=np.minimum(1.,np.maximum(0.,dn))
        if rule==0:pre=rt*pre+(1-rt)*s;post=rt*post+(1-rt)*factor
        for edge in range(edges):
            i,j=src[edge],dst[edge]
            if rule==0:local=pre[i]*factor[j]
            else:
                x,y=s[i]-pre[i],factor[j]-post[j]
                if rule==2:x,y=max(0.,x),max(0.,y)
                local=x*y
            e[edge]=min(1.,max(-1.,re*e[edge]+(1-re)*min(1.,max(-1.,local))))
        if rule!=0:pre=rt*pre+(1-rt)*s;post=rt*post+(1-rt)*factor
        r=outcome[tick]
        release=.1*(1-min(1.,max(0.,-r)))+.8*max(0.,r)
        c=max(0.,c+release-.2*c)
        if tick>=warmup and control!=3:
            for edge in range(edges):
                j=dst[edge];gate=0.
                if 8<=j<16:gate=c/(.5+c)-.5
                elif 16<=j<24:gate=-(c/(.5+c)-.5)
                magnitude=abs(w[edge])+lr*gate*e[edge]
                if magnitude<0. or magnitude>.2:projections[0]+=1
                w[edge]=np.sign(w[edge])*min(.2,max(0.,magnitude))
        q=rq*q+(1-rq)*sn
        if tick>=warmup and control!=3 and strength>0:
            for edge in range(edges):
                if w[edge]>0:
                    log_scale=min(max_log,max(-max_log,strength*(target-q[dst[edge]])))
                    candidate=w[edge]*np.exp(log_scale)
                    if candidate>.2:projections[1]+=1
                    w[edge]=min(.2,candidate)
        s,d,a=sn,dn,an;states[tick,0]=s;states[tick,1]=d;states[tick,2]=a
        if tick>=warmup:
            phase=0
            while phase<3 and tick>=phase_ends[phase+1]:phase+=1
            for neuron in range(8,24):
                moments[phase,0]+=s[neuron];moments[phase,1]+=(q[neuron]-target)**2
                if s[neuron]>=.99:moments[phase,2]+=1
            counts[phase]+=16
        if snapshot<len(phase_ends) and tick+1==phase_ends[snapshot]:
            snapshots[snapshot]=w;means[snapshot]=q;snapshot_traces[snapshot,0]=pre;snapshot_traces[snapshot,1]=post
            snapshot_e[snapshot]=e;snapshot_c[snapshot]=c;snapshot+=1
    return states,snapshots,means,snapshot_traces,snapshot_e,snapshot_c,moments,counts,projections


@numba.njit(cache=True)
def probe(src,dst,weight,background):
    # Four probes: no cue, A, B, untrained positive control sources 24:28.
    output=np.empty((4,128,3,32))
    rd,ra=np.exp(-1/4.),np.exp(-1/25.)
    for condition in range(4):
        s=np.zeros(32);d=np.zeros(32);a=np.zeros(32)
        for tick in range(128):
            drive=np.zeros(32)
            for i in range(8):drive[i]=background
            for i in range(24,32):drive[i]=background
            if 16<=tick<32 and condition>0:
                first=(condition-1)*4 if condition<3 else 24
                for i in range(first,first+4):drive[i]+=.4
            current=np.zeros(32)
            for edge in range(len(src)):current[dst[edge]]+=weight[edge]*s[src[edge]]
            d=rd*d+(1-rd)*np.tanh(current)
            next_s=np.minimum(1.,np.maximum(0.,.7*s+.24*np.tanh(.5*current+.5*d-.3*a+drive)))
            a=ra*a+(1-ra)*next_s;s=next_s
            output[condition,tick,0]=s;output[condition,tick,1]=d;output[condition,tick,2]=a
    return output


def build_torch(f,row,study,device="cpu",theta=None):
    base=build_centered(f,dict(rule=row["rule"],tau=32.,control="frozen" if row["control"]=="frozen" else "paired"),
        dict(learning_rate=study["learning_rate"],baseline_tau_ticks=64.),device=device)
    options={name:getattr(base.config,name) for name in base.config.__dataclass_fields__}
    options.update(scaling_strength=row["strength"] if row["control"]!="frozen" else 0.,
        homeostatic_decay=float(np.exp(-1/study["mean_tau_ticks"])),target_activity=study["target_activity"],maximum_log_scale=study["maximum_log_scale"])
    cls=HomeostaticDendriticMatrixRuntime if theta is None else HomeostaticDendriticPELSRuntime
    return cls(base.topology,base.compartment_dynamics,base.state,chemistry=base.chemistry,receptors=base.receptors,
        neuron_region=base.neuron_region,config=HomeostaticPlasticityConfig(**options),**({} if theta is None else dict(theta=theta)))


def main():
    path=ROOT/"results/protocols/homeostatic_learning_20261209.json";protocol=json.loads(path.read_text());st=protocol["study"]
    for name,value in protocol["source_sha256"].items():assert digest((ROOT/name).read_bytes())==value,name
    assert protocol["locked_before_run"]
    combinations=grid(st);data=ROOT/"data/homeostatic_learning";data.mkdir(parents=True,exist_ok=True)
    state_path=data/"all_states.npy"
    traces=np.lib.format.open_memmap(state_path,mode="w+",dtype=np.float64,shape=(len(combinations),st["steps"],3,32))
    fixtures={};arrays={};rows=[];started=time.perf_counter()
    fields=("weight_snapshots","mean_snapshots","trace_snapshots","eligibility_snapshots","concentration_snapshots","phase_moments","phase_counts","projection_counts")
    collected={name:[] for name in fields};probes=[]
    for index,(seed,bg,rule,strength,control) in enumerate(combinations):
        key=f"seed{seed}_bg{bg:g}"
        if key not in fixtures:fixtures[key]=fixture(seed,bg,st)
        f=fixtures[key]
        values=simulate(f["src"],f["dst"],f["weight"],f["soma_drive"],f["dendritic_drive"],f["outcome_"+control],
            f["phase_ends"],RULES.index(rule),strength,st["controls"].index(control),st["learning_rate"],
            st["target_activity"],st["mean_tau_ticks"],st["maximum_log_scale"],st["warmup_ticks"])
        traces[index]=values[0]
        for name,value in zip(fields,values[1:]):collected[name].append(value)
        probes.append(np.stack([probe(f["src"],f["dst"],w,bg) for w in values[1]]))
        rows.append(dict(index=index,seed=seed,background=bg,rule=rule,strength=strength,control=control,fixture=key,
            trace_sha256=digest(values[0].tobytes()),all_finite=bool(np.isfinite(values[0]).all()),
            sign_preserved=bool(np.all(values[1]*f["weight"][None,:]>=0))))
        if (index+1)%30==0:print(f"{index+1}/{len(combinations)} repeated trajectories",flush=True)
    traces.flush();del traces
    archive={name:np.array(value) for name,value in collected.items()};archive["probe_states"]=np.array(probes)
    for key,f in fixtures.items():
        for name,value in f.items():archive[key+"__"+name]=value
    output=ROOT/"results/raw/mainline/homeostatic_learning_cpu.json";bundle=output.with_suffix(".npz")
    np.savez_compressed(bundle,**archive)
    h=hashlib.sha256()
    with state_path.open("rb") as stream:
        while block:=stream.read(8*1024*1024):h.update(block)
    output.write_text(json.dumps(dict(protocol=protocol,protocol_sha256=digest(path.read_bytes()),source_sha256=protocol["source_sha256"],
        states_file=state_path.relative_to(ROOT).as_posix(),states_sha256=h.hexdigest(),
        archive_file=bundle.relative_to(ROOT).as_posix(),archive_sha256=digest(bundle.read_bytes()),runs=rows,
        elapsed_seconds=time.perf_counter()-started,environment=dict(numpy=np.__version__,numba=numba.__version__,torch=torch.__version__),
        scope="synthetic repeated local learning, exogenous signed modulation, no learned critic; no biological time, behavioral task accuracy, global stability or GPU speed claim"),indent=2,allow_nan=False)+"\n")
    print(f"saved {len(rows)} trajectories / {len(rows)*st['steps']} ticks in {time.perf_counter()-started:.1f}s")


if __name__=="__main__":main()
