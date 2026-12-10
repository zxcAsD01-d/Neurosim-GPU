"""Descriptive five-seed summaries and scientific plots; no winner selection."""
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

ROOT=Path(__file__).resolve().parents[1]


def main():
    path=ROOT/"results/raw/mainline/centered_plasticity_cpu.json";result=json.loads(path.read_text())
    study=result["protocol"]["study"];groups=defaultdict(list)
    keys=("background","initial","rule","tau","delay","control")
    for row in result["runs"]:groups[tuple(row[k] for k in keys)].append(row)
    summary=[]
    for key,rows in sorted(groups.items()):
        assert len(rows)==5 and sorted(r["seed"] for r in rows)==study["seeds"]
        metrics={}
        for name,values in {
            "cue_change":[r["metrics"]["cue_d1"]["mean_magnitude_change"] for r in rows],
            "control_change":[r["metrics"]["control_d1"]["mean_magnitude_change"] for r in rows],
            "control_absolute_change":[r["metrics"]["control_d1"]["mean_absolute_change"] for r in rows],
            "contrast":[r["metrics"]["contrast_d1"] for r in rows],
            "tail_mean_soma":[r["metrics"]["tail_mean_soma"] for r in rows],
            "weight_L1_change":[r["metrics"]["final_weight_L1_change"] for r in rows],
        }.items():
            metrics[name]=dict(mean=float(np.mean(values)),population_sd=float(np.std(values)),
                minimum=float(np.min(values)),maximum=float(np.max(values)),seeds=5)
        summary.append(dict(zip(keys,key),metrics=metrics))
    by={tuple(r[k] for k in keys):r for r in summary}
    paired=[]
    for row in result["runs"]:
        if row["control"]!="paired":continue
        base=next(r for r in groups[(row["background"],row["initial"],"trace",row["tau"],row["delay"],row["control"])] if r["seed"]==row["seed"])
        denominator=base["metrics"]["control_d1"]["mean_absolute_change"]
        paired.append(dict(index=row["index"],baseline_index=base["index"],
            control_absolute_change_ratio=row["metrics"]["control_d1"]["mean_absolute_change"]/denominator if denominator else None,
            cue_signed_change_ratio=row["metrics"]["cue_d1"]["mean_magnitude_change"]/base["metrics"]["cue_d1"]["mean_magnitude_change"] if base["metrics"]["cue_d1"]["mean_magnitude_change"] else None))
    out=ROOT/"results/raw/mainline/centered_plasticity_summary.json"
    out.write_text(json.dumps(dict(artifact_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        summarizer_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),conditions=summary,paired_seed_ratios=paired,
        scope="descriptive arithmetic means/population SD over five fixed seeds; no confidence intervals, significance or biologically optimal rule claim"),indent=2,allow_nan=False)+"\n")
    colors=dict(trace="#64748b",instant="#b88428",covariance="#2476bb",positive_covariance="#14977d")
    labels=dict(trace="Legacy pair trace",instant="Instant product",covariance="Signed covariance",positive_covariance="Positive deviations")
    figure_dir=ROOT/"results/figures/centered_plasticity";figure_dir.mkdir(parents=True,exist_ok=True)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    for rule in study["rules"]:
        for axis,metric in zip(axes,["cue_change","control_absolute_change"]):
            points=[by[(bg,"zero",rule,16.,32,"paired")]["metrics"][metric] for bg in study["backgrounds"]]
            axis.errorbar(study["backgrounds"],[p["mean"] for p in points],yerr=[p["population_sd"] for p in points],
                          color=colors[rule],label=labels[rule],marker="o",capsize=3)
    axes[0].set(xlabel="Mean source background drive",ylabel="Cue/D1 excitatory signed magnitude change",title="Less background credit also changes cue amplitude")
    axes[1].set(xlabel="Mean source background drive",ylabel="Control/D1 excitatory absolute change",title="Absolute control change avoids cancellation")
    axes[0].legend(fontsize=8);fig.suptitle("Five seeds; zero initial states; eligibility tau=16, outcome delay=32 ticks")
    fig.savefig(figure_dir/"background_credit.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    for axis,tau in zip(axes,study["eligibility_tau_ticks"]):
        for rule in study["rules"]:
            points=[by[(.12,"zero",rule,tau,delay,"paired")]["metrics"]["contrast"] for delay in study["delays_ticks"]]
            axis.errorbar(study["delays_ticks"],[p["mean"] for p in points],yerr=[p["population_sd"] for p in points],
                          color=colors[rule],label=labels[rule],marker="o",capsize=3)
        axis.set(xlabel="Outcome delay from base tick (arbitrary ticks)",ylabel="Cue minus control signed magnitude change",title=f"Eligibility tau={tau:g}; background=.12")
        axis.axhline(0,color="#444444",lw=.7)
    axes[0].legend(fontsize=8);fig.suptitle("Delay tradeoff; equal coefficients, no effect-size normalization")
    fig.savefig(figure_dir/"delay_tradeoff.png",dpi=160);plt.close(fig)
    fig,axes=plt.subplots(1,2,figsize=(12,4.6),layout="constrained")
    controls=study["controls"];positions=np.arange(len(controls));width=.19
    for j,rule in enumerate(study["rules"]):
        for axis,metric in zip(axes,["cue_change","contrast"]):
            points=[by[(.12,"zero",rule,64.,96,control)]["metrics"][metric] for control in controls]
            axis.bar(positions+(j-1.5)*width,[p["mean"] for p in points],width,
                     yerr=[p["population_sd"] for p in points],label=labels[rule],color=colors[rule],capsize=2)
            axis.set_xticks(positions,controls,rotation=15)
            axis.set_yscale("symlog",linthresh=1e-6);axis.axhline(0,color="#444444",lw=.7)
    axes[0].set(ylabel="Cue/D1 signed magnitude change",title="Temporal controls: absolute cue modification")
    axes[1].set(ylabel="Cue minus control signed change",title="Temporal controls: selectivity contrast")
    axes[0].legend(fontsize=8);fig.suptitle("Background .12, tau64, delay96; symlog linear threshold 1e-6")
    fig.savefig(figure_dir/"temporal_controls.png",dpi=160);plt.close(fig)
    print(f"saved {len(summary)} five-seed summaries, {len(paired)} paired ratios and 3 figures")
    for rule in study["rules"]:
        r=by[(.12,"zero",rule,16.,32,"paired")];print(rule,json.dumps(r["metrics"]))


if __name__=="__main__":main()
