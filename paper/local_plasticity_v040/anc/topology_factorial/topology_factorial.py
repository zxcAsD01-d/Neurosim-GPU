"""Cross-topology factorial of the v0.3.0 repeated-learning assay."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone, timedelta
import hashlib
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np

HERE = Path(__file__).resolve().parent
PARENT = Path('results/extensions/dose_match_30seed_20261210/protocol.json')
FAMILIES = ('dense', 'sparse')
GRAPH_IDS = range(16)
STRENGTHS = (0., .01, .02)
MODES_TO_TEST = ('fixed_sign', 'soft_bound')
ENDPOINTS = ('acquisition', 'retention', 'untrained')


def hash_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + '\n', encoding='utf8')
    temp.replace(path)


def lock(release, dest):
    dest.mkdir(parents=True, exist_ok=True)
    path = dest / 'protocol.json'
    if path.exists():
        raise FileExistsError(path)
    parent = json.loads((release / PARENT).read_text())
    sources = {name: hash_file(release / name) for name in parent['source_sha256']}
    assert sources == parent['source_sha256']
    protocol = dict(locked_at=datetime.now(timezone(timedelta(hours=8))).isoformat(),
        design_history='External to the original pilot and 30-seed comparison. Designed after those results and locked locally before generating any new fixtures or results.',
        study=parent['study'], source_hashes=sources, parent_protocol_sha256=hash_file(release / PARENT),
        driver_sha256=hash_file(Path(__file__)), rates=[.2, parent['learning_rate']], scaling=list(STRENGTHS),
        induction='covariance', rules=list(MODES_TO_TEST), outcome='learning',
        topologies=[dict(family=f, graph=i, wiring_seed=41000+k*1000+i,
            input_seeds=list(range(21000+k*1000+4*i,21004+k*1000+4*i)))
            for k,f in enumerate(FAMILIES) for i in GRAPH_IDS],
        topology_description='Random directed Hamiltonian recipient cycle. Dense retains all 256 projections. Sparse keeps half the feedforward edges, balancing all four source groups within each receptor class. Same 32 units, weight distribution, and inputs.',
        primary_estimand='Untrained drift: (soft - additive) at kappa=.02 minus (soft - additive) at kappa=0, per topology after averaging four paired inputs.',
        primary_inference='Four two-sided exact sign tests (2 topology families x 2 rates), Holm at 0.05. Exact zero interactions excluded from sign test. Mean and pointwise percentile-bootstrap topology intervals (20000 resamples, independent RNG streams 44100 through 44103).',
        descriptive='All rule-rate-scaling cells and stage probe contrasts, within-scaling rule contrasts, retention and acquisition interaction summaries, clipping counts. Kappa=.01 is descriptive; no claims over a continuous parameter range.',
        verification='Bitwise archived seed-86 fixed-sign and soft-bound control bridge, all 6 published factorial intersections; separate NumPy state/probe replays for all 12 cells on the first stochastic fixture of the first two graphs of each family.')
    save_json(path, protocol)
    print(f'Locked {path} sha256={hash_file(path)}', flush=True)


def imports(release):
    sys.path[:0]=[str(release/'benchmarks'),str(release/'scripts'),str(release/'src')]
    from homeostatic_learning_study import fixture, probe
    from typed_synapse_study import FIELDS, MODES, RULES, simulate
    from verify_dose_matched_synapse import replay_group, replay_probes
    return fixture, probe, FIELDS, MODES, RULES, simulate, replay_group, replay_probes


def wiring(spec):
    rng = np.random.default_rng(spec['wiring_seed'])
    ring = rng.permutation(np.arange(8,24))
    pairs = list(zip(ring, np.roll(ring, -1)))
    for first in (0,4,24,28):
        for target in (8,16):
            recipients=rng.permutation(np.arange(target,target+8))
            for left,right in recipients.reshape(-1,2):
                if spec['family']=='dense':
                    pairs.extend((node, j) for node in range(first,first+4) for j in (left,right))
                else:
                    groups=rng.permutation(np.arange(first,first+4)).reshape(2,2)
                    pairs.extend((node,j) for j, group in zip((left,right),groups) for node in group)
    edges = np.array(sorted(pairs),dtype=np.int64)
    src,dst=edges[:,0],edges[:,1]
    sparse=spec['family']=='sparse'
    assert len(edges)==(144 if sparse else 272) and len(set(map(tuple,edges)))==len(edges)
    assert np.all(np.bincount(dst,minlength=32)[8:24]==(9 if sparse else 17))
    for base in (0,4,24,28):
        mask=(src>=base)&(src<base+4)
        for receptor in (8,16):
            sample=mask&(dst>=receptor)&(dst<receptor+8)
            np.testing.assert_array_equal(np.bincount(src[sample],minlength=32)[base:base+4],4 if sparse else 8)
    return np.ascontiguousarray(src),np.ascontiguousarray(dst)


def initial_weights(f, src, dst):
    weights=np.empty(len(src)); feedforward=(src<8)|(src>=24)
    dense=np.zeros((32,32)); dense[f['src'],f['dst']]=f['weight']
    weights[feedforward]=dense[src[feedforward],dst[feedforward]]
    weights[~feedforward]=dense[src[~feedforward],8+(src[~feedforward]-7)%16]
    assert np.all((np.abs(weights)>=.02)&(np.abs(weights)<=.06))
    return weights


def simulate_cell(f, st, rate, mode, scale, impl):
    _, probe, _, modes, rules, simulate, _, _=impl
    values=simulate(f['src'],f['dst'],f['weight'],f['soma_drive'],f['dendritic_drive'],
        f['outcome_learning'],f['phase_ends'],rules.index('covariance'),modes.index(mode),scale,
        False,rate,st['target_activity'],st['mean_tau_ticks'],st['maximum_log_scale'],st['warmup_ticks'])
    probes=np.stack([probe(f['src'],f['dst'],weights,st['validation_background']) for weights in values[1]])
    assert np.isfinite(values[0]).all() and np.all(values[1]*f['weight']>=0) and np.max(np.abs(values[1]))<=.2
    return values,probes


def archived_bridge(release, protocol, impl):
    st=protocol['study']; f=impl[0](86,st['validation_background'],st)
    with np.load(release/'review_data/primary/seed_86.npz') as archive:
        for variant, mode, rate in ((1,'fixed_sign',protocol['rates'][0]),(2,'soft_bound',protocol['rates'][0]),(3,'soft_bound',protocol['rates'][1])):
            for k,scale in enumerate((0.,.02)):
                idx=variant*8+k*4
                vals,probes=simulate_cell(f,st,rate,mode,scale,impl)
                for field,array in zip(impl[2],vals[1:]):
                    np.testing.assert_array_equal(array,archive[field][idx])
                np.testing.assert_array_equal(probes[:,:3,16:80,0,8:16],archive['probe_D1_window'][idx])
    return 6


def work_one(args):
    release,dest,protocol,spec=args
    impl=imports(release); st=protocol['study']; src,dst=wiring(spec)
    cases=list(product(protocol['rates'],MODES_TO_TEST,STRENGTHS))
    stored_w,stored_means,stored_initial,clipping=[],[],[],[]
    hashes=[]; maxima={}; replays=0
    for seed in spec['input_seeds']:
        f=impl[0](seed,st['validation_background'],st)
        weight=initial_weights(f,src,dst)
        f.update(src=src,dst=dst,weight=weight)
        keep_details=(spec['graph']<2 and seed==spec['input_seeds'][0]); all_values=[]; all_probes=[]; rows=[]
        weights,means,clip=[],[],[]
        for i,(rate,mode,scale) in enumerate(cases):
            vals,probes=simulate_cell(f,st,rate,mode,scale,impl)
            hashes.append(hashlib.sha256(vals[0].tobytes()).hexdigest())
            weights.append(vals[1]); means.append(probes[:,:3,16:80,0,8:16].mean(axis=(2,3))); clip.append(vals[-1]);
            if keep_details:
                all_values.append(vals);all_probes.append(probes)
                rows.append(dict(index=i, rule='covariance', weight_rule=mode, strength=scale, control='learning', learning_rate=rate, background=st['validation_background']))
        if keep_details:
            checks={key:np.stack([v[k] for v in all_values]) for k,key in enumerate(impl[2],1)}
            checks['probe_states']=np.stack(all_probes)
            impl[6](f,rows,st,checks,np.stack([v[0] for v in all_values]),maxima)
            impl[7](f,rows,checks,maxima)
            replays += len(rows)
        stored_initial.append(weight);stored_w.append(weights);stored_means.append(means);clipping.append(clip)
    name=f"{spec['family']}-{spec['graph']:02}"
    with (dest/(name+'.tmp')).open('wb') as stream:
        np.savez_compressed(stream,src=src,dst=dst,initial=stored_initial,weights=stored_w,probe_means=stored_means,clip_counts=clipping)
    (dest/(name+'.tmp')).replace(dest/(name+'.npz'))
    save_json(dest/(name+'.json'),dict(spec=spec,cases=cases,state_hashes=hashes,independent_replays=replays,maximum_replay_error=maxima))
    return name,replays


def run(release,dest,workers):
    p=json.loads((dest/'protocol.json').read_text()); assert p['driver_sha256']==hash_file(Path(__file__))
    assert p['parent_protocol_sha256']==hash_file(release/PARENT)
    assert all(hash_file(release/n)==v for n,v in p['source_hashes'].items())
    bridge=archived_bridge(release,p,imports(release));save_json(dest/'archived_bridge.json',dict(seed=86,cases=bridge,agreement='bitwise'))
    print(f'Archived bridge: {bridge} bitwise matches',flush=True)
    def is_done(spec):
        prefix=dest/f"{spec['family']}-{spec['graph']:02}"
        return prefix.with_suffix('.json').exists() and prefix.with_suffix('.npz').exists()
    remaining=[(release,dest,p,s) for s in p['topologies'] if not is_done(s)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for i,(name,replays) in enumerate(pool.map(work_one,remaining),1):
            print(f'{i}/{len(remaining)} {name} complete; {replays} replayed',flush=True)


if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('action',choices=('lock','run'));a.add_argument('--release',type=Path,required=True);a.add_argument('--out',type=Path,default=HERE/'evidence');a.add_argument('--workers',type=int,default=4)
    ns=a.parse_args();release=ns.release.resolve();dest=ns.out.resolve()
    if ns.action=='lock':lock(release,dest)
    else:run(release,dest,ns.workers)
