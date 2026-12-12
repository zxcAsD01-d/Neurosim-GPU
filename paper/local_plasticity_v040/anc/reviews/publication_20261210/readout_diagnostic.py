"""Follow-up descriptive signed held-out decoder margins and feature/noise scales."""
from pathlib import Path
import json
import numpy as np
HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
READ=ROOT/'results/extensions/noisy_readout_20261210'
rows=[]
for seed in range(86,116):
    meta=json.loads((READ/f'seed_{seed}.json').read_text())
    with np.load(READ/f'seed_{seed}.npz',allow_pickle=False) as z:
        y=z['test_labels'];noise=z['test_noise']
        for row in meta['records']:
            if row['rule']!='covariance' or row['strength']!=.02:continue
            x=z[f"features_{row['index']}"];model=z[f"models_{row['index']}"][1]
            mean,sd,b=model
            for stage in range(5):
                xx=x[stage,64:];margin=((xx-mean)/sd)@b
                pos,neg=margin[y>0],margin[y<0]
                pooled=np.sqrt((pos.var(ddof=1)+neg.var(ddof=1))/2)
                dprime=(pos.mean()-neg.mean())/max(pooled,1e-12)
                np.testing.assert_allclose(dprime,row['acquisition_decoder_transfer'][stage]['margin_dprime'],rtol=1e-12,atol=1e-12)
                noiseless=xx-noise
                sep=noiseless[y>0].mean(0)-noiseless[y<0].mean(0)
                rows.append(dict(seed=seed,variant=row['variant'],control=row['control'],stage=stage,
                    signed_margin_dprime=float(dprime),mean_absolute_noiseless_feature_class_gap=float(np.mean(np.abs(sep))),
                    accuracy=row['acquisition_decoder_transfer'][stage]['accuracy']))
groups=[]
for control in ['learning','frozen']:
    for variant in ['legacy','soft_matched']:
        for stage in range(5):
            rr=[r for r in rows if (r['control'],r['variant'],r['stage'])==(control,variant,stage)]
            assert len(rr)==30
            groups.append(dict(control=control,variant=variant,stage=stage,
                mean_signed_dprime=float(np.mean([r['signed_margin_dprime'] for r in rr])),
                negative_signed_dprime_seeds=sum(r['signed_margin_dprime']<0 for r in rr),
                mean_absolute_noiseless_feature_class_gap=float(np.mean([r['mean_absolute_noiseless_feature_class_gap'] for r in rr])),
                mean_accuracy=float(np.mean([r['accuracy'] for r in rr]))))
report=dict(status='passed',scope='Follow-up descriptive diagnostic; no significance tests or noise ablation. Labels retain A/B identity across stages.',
    readout_groups=groups,records=rows,observation_noise_sd=.01,
    note='Noiseless here removes only the known additive observation noise; stochastic input variation remains.')
(HERE/'readout_diagnostic.json').write_text(json.dumps(report,indent=2)+'\n')
print(json.dumps(dict(status='passed',groups=groups),indent=2))
