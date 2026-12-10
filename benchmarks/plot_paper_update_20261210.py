from pathlib import Path
import json
import itertools
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

ROOT=Path(__file__).resolve().parents[1]
EXT=ROOT/'results/extensions/dose_match_30seed_20261210'
READ=ROOT/'results/extensions/noisy_readout_20261210'
OUT=ROOT/'paper/arxiv_local_plasticity_20261210/figures'
OUT.mkdir(parents=True,exist_ok=True)

def load(p): return json.loads(Path(p).read_text(encoding='utf-8'))

def dose():
    d=load(EXT/'statistics.json')
    selected=[x for x in d['comparisons'] if x['rule']=='covariance' and x['scaling_strength']==0.02]
    names=['Acquisition gain','Absolute retention drift','Untrained-edge change']
    legacy=[x['legacy']['mean'] for x in selected]
    matched=[x['soft_matched']['mean'] for x in selected]
    le=[x['legacy']['sample_sd']/np.sqrt(30) for x in selected]
    me=[x['soft_matched']['sample_sd']/np.sqrt(30) for x in selected]
    fig,axes=plt.subplots(1,3,figsize=(9.1,3.5),constrained_layout=True)
    for i,ax in enumerate(axes):
        ax.bar([0,1],[legacy[i],matched[i]],width=.65,yerr=[le[i],me[i]],capsize=3,color=['#6b7280','#2f7f77'])
        ax.set_xticks([0,1],['Legacy','Matched']);ax.set_title(names[i],fontsize=10)
        ax.grid(axis='y',alpha=.2);ax.ticklabel_format(axis='y',style='sci',scilimits=(-2,2))
    axes[0].set_ylabel('Mean endpoint (dimensionless)')
    fig.suptitle('30-seed covariance replication; background=0.12, scaling=0.02',fontsize=11)
    fig.savefig(OUT/'dose_matched_tradeoff.png',dpi=220); plt.close(fig)

def readout():
    d=load(READ/'summary.json')
    chosen=[x for x in d['groups'] if x['rule']=='covariance' and x['strength']==0.02 and x['control']=='learning' and x['variant'] in ('legacy','soft_matched')]
    fig,ax=plt.subplots(figsize=(8.4,3.7),constrained_layout=True)
    stages=['Initial','Acquired','Reversed','Cued retain','Final']
    for x in chosen:
        vals=np.array(x['acquisition_decoder_transfer']['mean'])*100
        ax.plot(stages,vals,marker='o',label='Legacy' if x['variant']=='legacy' else 'Dose-matched soft bound')
    ax.axhline(50,color='#999',ls='--',lw=.8,label='Chance')
    ax.set_ylim(40,65); ax.set_ylabel('Held-out cue accuracy (%)'); ax.grid(alpha=.2); ax.legend(frameon=False,fontsize=8)
    ax.set_title('Exploratory fixed-decoder transfer; 30 seed means')
    fig.savefig(OUT/'noisy_readout_transfer.png',dpi=220); plt.close(fig)

if __name__=='__main__': dose(); readout(); print('saved updated paper figures')
