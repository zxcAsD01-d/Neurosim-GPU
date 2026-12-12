"""Recompute topology-level contrasts and render the forest/trajectory panels."""
import argparse
from pathlib import Path
import json

import numpy as np
from scipy.stats import binomtest

from topology_factorial import ENDPOINTS, MODES_TO_TEST, STRENGTHS, hash_file, save_json


def bootstrap_summary(values, indices):
    means = values[indices].mean(axis=1)
    return dict(mean=float(values.mean()), interval=np.quantile(means,[.025,.975]).tolist(),
        positive=int((values>0).sum()), negative=int((values<0).sum()), n=len(values))


def calculate(root):
    protocol=json.loads((root/'protocol.json').read_text()); rates=protocol['rates']
    cells={}; sources={}; maximum={}; replays=0; totals={}; clipping={}
    for spec in protocol['topologies']:
        family=spec['family']; name=f"{family}-{spec['graph']:02}"
        manifest=json.loads((root/(name+'.json')).read_text()); assert manifest['spec']==spec
        expected_cases=[[rate,mode,scale] for rate in rates for mode in MODES_TO_TEST for scale in STRENGTHS]
        assert manifest['cases']==expected_cases and len(manifest['state_hashes'])==48
        replays+=manifest['independent_replays']
        for key,val in manifest['maximum_replay_error'].items(): maximum[key]=max(maximum.get(key,0),val)
        with np.load(root/(name+'.npz')) as z:
            src=z['src']; initial=z['initial']; weights=z['weights']; probes=z['probe_means']
            mask=(src>=24)&(src<28)
            assert np.all(initial[:,mask]>0) and probes.shape==(4,12,5,3)
            assert np.max(np.abs(weights))<=.2 and np.isfinite(probes).all()
            c=probes[:,:,:,1]-probes[:,:,:,2]
            u=np.abs(np.abs(weights[:,:,4,mask])-np.abs(initial[:,None,mask])).mean(axis=-1)
            endpoints=np.stack((c[:,:,1]-c[:,:,0],np.abs(c[:,:,4]-c[:,:,2]),u),axis=-1)
            cell=endpoints.reshape(4,2,2,3,3).mean(axis=0)
            cells.setdefault(family,[]).append(cell)
            means=c.reshape(4,2,2,3,5).mean(axis=0)
            totals.setdefault(family,[]).append(means)
            counts=z['clip_counts'].reshape(4,2,2,3,2).sum(axis=0)
            clipping.setdefault(family,[]).append(counts)
        for suffix in ('.npz','.json'): sources[name+suffix]=hash_file(root/(name+suffix))
    assert replays==48 and sum(len(x) for x in cells.values())==32
    result=dict(trajectories=1536, graphs=32, inputs_per_graph=4, independent_replays=replays, maximum_replay_error=maximum,
        protocol_sha256=hash_file(root/'protocol.json'), archived_bridge=json.loads((root/'archived_bridge.json').read_text()), records=sources, families={})
    primary=[]
    for j,(fam,entries) in enumerate(cells.items()):
        v=np.stack(entries); diff=v[:,:,1]-v[:,:,0]
        result['families'][fam]=dict(cell_means=v.mean(axis=0).tolist(), stage_contrast_means=np.mean(totals[fam],axis=0).tolist(),
            clipping_counts=np.sum(clipping[fam],axis=0).tolist(),rate_summaries=[])
        for i,rate in enumerate(rates):
            bootstrap=np.random.default_rng(44100+2*j+i).integers(0,len(v),size=(20000,len(v)))
            means={}; interactions={}
            for k,endpoint in enumerate(ENDPOINTS):
                means[endpoint]=[bootstrap_summary(diff[:,i,t,k],bootstrap) for t in range(3)]
                interaction=diff[:,i,2,k]-diff[:,i,0,k]
                interaction_result=bootstrap_summary(interaction,bootstrap)
                if endpoint=='untrained':
                    nonzero=interaction_result['positive']+interaction_result['negative']
                    interaction_result['p']=binomtest(interaction_result['positive'],nonzero).pvalue if nonzero else 1.
                    primary.append(interaction_result)
                interactions[endpoint]=interaction_result
            result['families'][fam]['rate_summaries'].append(dict(rate=rate,by_endpoint=means,interactions=interactions,graph_differences=diff[:,i].tolist()))
    adjusted=0.
    for i,rec in enumerate(sorted(primary,key=lambda x:x['p'])):
        adjusted=max(adjusted,min(1.,(len(primary)-i)*rec['p'])); rec['holm_p']=adjusted
    return result


def figure(result,dest):
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42})
    colors={'dense':'#184E77','sparse':'#A14522'}
    plot,axes=plt.subplots(2,2,figsize=(8.7,5.45),sharex=True,sharey=True,layout='constrained')
    for row,(family,panel) in enumerate(result['families'].items()):
        for col,entry in enumerate(panel['rate_summaries']):
            ax=axes[row,col]; color=colors[family]; y=100*np.array(entry['graph_differences'])[:,:,2]
            ax.axhline(0,color='#555555',linewidth=.85,linestyle='--',zorder=0)
            ax.plot(STRENGTHS,y.T,color=color,alpha=.18,linewidth=.9,zorder=1)
            m=entry['by_endpoint']['untrained']; means=100*np.array([x['mean'] for x in m]); bounds=100*np.array([x['interval'] for x in m]).T
            ax.errorbar(STRENGTHS,means,yerr=np.vstack((means-bounds[0],bounds[1]-means)),color=color,marker='o',linewidth=2,capsize=4,zorder=2)
            ax.set_title(f'{chr(65+row*2+col)}  {family.capitalize()} projections, '+rf'$\eta={entry["rate"]:.4g}$',loc='left',fontweight='bold')
            ax.set_xticks(STRENGTHS,['0','0.01','0.02']); ax.grid(axis='y',alpha=.17)
    plot.supylabel(r'Soft minus additive uncued drift ($\times 10^{-2}$)',fontsize=11)
    plot.supxlabel(r'Activity scaling $\kappa$',fontsize=11)
    plot.savefig(dest,bbox_inches='tight',metadata={'Title':'Topology factorial','CreationDate':None})
    plt.close(plot)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('evidence',type=Path);p.add_argument('--output',type=Path,required=True);p.add_argument('--figure',type=Path);args=p.parse_args()
    result=calculate(args.evidence);save_json(args.output,result)
    if args.figure:figure(result,args.figure)
    for family, group in result['families'].items():
        for rate in group['rate_summaries']:
            print(family,f'{rate["rate"]:.7f}',rate['interactions']['untrained'],[x['mean'] for x in rate['by_endpoint']['untrained']])
