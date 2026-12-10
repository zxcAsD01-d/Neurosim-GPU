"""Post-review intervention; no changes to the locked experiment or test family.

Reuse the frozen simulator with only two retention-phase switches. The baseline
must reproduce all archived snapshots and complete-state hashes exactly.
"""
from pathlib import Path
import hashlib,json,sys,importlib.util
import numpy as np

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
EXT=ROOT/'results/extensions/dose_match_30seed_20261210'
OUT=HERE/'retention_diagnostic'
OUT.mkdir(exist_ok=True)
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(p,v):p.write_text(json.dumps(v,indent=2,allow_nan=False)+'\n',encoding='utf8')

def build_kernel():
    original=(ROOT/'benchmarks/typed_synapse_study.py').read_text()
    kernel=original[original.index('@numba.njit'):original.index('\ndef build_torch')]
    old='strength, frozen, lr, target, tau_mean, max_log, warmup):'
    assert kernel.count(old)==1
    kernel=kernel.replace(old,'strength, frozen, lr, target, tau_mean, max_log, warmup, retention_mode):')
    old='if tick >= warmup and not frozen:'
    assert kernel.count(old)==1
    kernel=kernel.replace(old,'if tick >= warmup and not frozen and not (tick >= phase_ends[2] and retention_mode == 1):')
    old='if tick >= warmup and not frozen and strength > 0:'
    assert kernel.count(old)==1
    kernel=kernel.replace(old,'if tick >= warmup and not frozen and strength > 0 and not (tick >= phase_ends[2] and retention_mode == 2):')
    h=(ROOT/'benchmarks/homeostatic_learning_study.py').read_text()
    start=h.index('@numba.njit',h.index('\ndef simulate'))
    probe=h[start:h.index('\ndef build_torch')]
    path=OUT/'retention_kernel.py'
    path.write_text('import numba\nimport numpy as np\n\n'+kernel+'\n'+probe,encoding='utf8')
    spec=importlib.util.spec_from_file_location('retention_kernel',path)
    mod=importlib.util.module_from_spec(spec);sys.modules[spec.name]=mod;spec.loader.exec_module(mod)
    return mod

def contrast(p):
    return np.array([np.mean(p[k,1,16:80,0,8:16]-p[k,0,16:80,0,8:16])-np.mean(p[k,2,16:80,0,8:16]-p[k,0,16:80,0,8:16]) for k in range(5)])

def main():
    protocol=json.loads((EXT/'protocol.json').read_text());st=protocol['study']
    srcfiles=['benchmarks/typed_synapse_study.py','benchmarks/homeostatic_learning_study.py']
    save(OUT/'protocol.json',dict(designed_after='Supplied review and original primary results',
        scope='Exploratory retention-only interventions; no new significance tests; fixed covariance condition.',
        source_sha256={p:sha(ROOT/p) for p in srcfiles},primary_protocol_sha256=sha(EXT/'protocol.json'),
        seeds=st['seeds'],variants=['legacy','soft_matched'],baseline_scaling=[0,.02],
        interventions={0:'unaltered baseline',1:'disable efficacy proposals after P2; retain scaling',2:'disable activity scaling after P2; retain efficacy proposals'},
        preservation='Original drives, neural/eligibility/chemical states, acquisition and reversal remain intact.'))
    mod=build_kernel();fields=('weight_snapshots','mean_snapshots','trace_snapshots','eligibility_snapshots','concentration_snapshots','phase_moments','phase_counts','projection_counts')
    records=[];hashes=0
    for seed in st['seeds']:
        meta=json.loads((EXT/f'seed_{seed}.json').read_text())
        with np.load(EXT/f'seed_{seed}.npz',allow_pickle=False) as z:
            f={k[9:]:z[k] for k in z.files if k.startswith('fixture__')}
            ring=(f['src']>=8)&(f['src']<24)
            assert int(ring.sum())==16
            np.testing.assert_array_equal(f['dst'][ring],8+(f['src'][ring]-8+1)%16)
            assert np.all(f['weight'][ring]>0)
            for row in meta['runs']:
                if row['rule']!='covariance' or row['control']!='learning' or row['variant'] not in ['legacy','soft_matched']:continue
                for intervention in ([0,1,2] if row['strength']==.02 else [0]):
                    out=mod.simulate(f['src'],f['dst'],f['weight'],f['soma_drive'],f['dendritic_drive'],f['outcome_learning'],f['phase_ends'],1,0 if row['variant']=='legacy' else 2,row['strength'],False,row['learning_rate'],st['target_activity'],st['mean_tau_ticks'],st['maximum_log_scale'],st['warmup_ticks'],intervention)
                    if intervention==0:
                        assert hashlib.sha256(out[0].tobytes()).hexdigest()==row['trace_sha256']
                        for name,array in zip(fields,out[1:]):np.testing.assert_array_equal(array,z[name][row['index']])
                        hashes+=1
                    probes=np.stack([mod.probe(f['src'],f['dst'],w,.12) for w in out[1]])
                    c=contrast(probes)
                    if intervention==0:np.testing.assert_allclose(c,row['metrics']['probe_D1_A_minus_B'],rtol=0,atol=3e-17)
                    mask=(f['src']>=24)&(f['weight']>0)
                    records.append(dict(seed=seed,variant=row['variant'],strength=row['strength'],intervention=intervention,
                        retention_drift=float(abs(c[4]-c[2])),probe_contrast=c.tolist(),
                        untrained_v_by_stage=(np.abs(out[1][:,mask])/.2).mean(axis=1).tolist(),
                        d1_activity_mean_by_stage=out[2][:,8:16].mean(axis=1).tolist(),
                        boundary_gate=(out[5]/(.5+out[5])-.5).tolist(),
                        phase_mean_activity=(out[6][:,0]/out[7]).tolist()))
                    del out
        if (seed-85)%5==0:print(f'{seed-85}/30 seeds; {hashes} baseline state hashes reproduced',flush=True)
    groups=[]
    for strength in [0,.02]:
        for variant in ['legacy','soft_matched']:
            for intervention in ([0,1,2] if strength else [0]):
                rr=[r for r in records if (r['strength'],r['variant'],r['intervention'])==(strength,variant,intervention)]
                assert len(rr)==30
                groups.append(dict(strength=strength,variant=variant,intervention=intervention,
                    mean_retention_drift=float(np.mean([r['retention_drift'] for r in rr])),
                    maximum_retention_drift=float(max(r['retention_drift'] for r in rr)),
                    mean_untrained_v_by_stage=np.mean([r['untrained_v_by_stage'] for r in rr],axis=0).tolist(),
                    mean_D1_activity_by_stage=np.mean([r['d1_activity_mean_by_stage'] for r in rr],axis=0).tolist(),
                    mean_boundary_gate=np.mean([r['boundary_gate'] for r in rr],axis=0).tolist()))
    save(OUT/'results.json',dict(status='passed',baseline_complete_state_hashes_reproduced=hashes,
        simulations=len(records),groups=groups,records=records,
        interpretation='Retrospective, conditional intervention in the same simulator; not independent validation or a new confirmatory family.'))
    print(json.dumps(dict(status='passed',baselines=hashes,simulations=len(records),groups=groups),indent=2))

if __name__=='__main__':main()
