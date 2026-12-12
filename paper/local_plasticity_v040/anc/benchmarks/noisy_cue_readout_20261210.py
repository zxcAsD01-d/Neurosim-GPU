"""Exploratory, split-sample linear cue decoding from frozen weight snapshots.

Lock this assay before generating new trials. It cannot measure behavioral
reward learning or catastrophic forgetting: A/B identity is available in the
fixed input topology, and acquisition/reversal intentionally changes outcomes.
"""
import argparse
from datetime import datetime
import hashlib
import itertools
import json
from pathlib import Path
import sys
import time
from zoneinfo import ZoneInfo

import numba
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
PARENT = ROOT / 'results/extensions/dose_match_30seed_20261210'
OUT = ROOT / 'results/extensions/noisy_readout_20261210'
STAGES = ['initial', 'acquired', 'reversed', 'cued_retention', 'uncued_retention']


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + '.tmp')
    temporary.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n', encoding='utf8')
    temporary.replace(path)


def lock():
    path = OUT / 'protocol.json'
    if path.exists():
        load_protocol()
        return
    records = {}
    for seed in range(86, 116):
        record = json.loads((PARENT / f'seed_{seed}.json').read_text())
        assert record['archive_sha256'] == sha(PARENT / record['archive_file'])
        records[str(seed)] = sha(PARENT / f'seed_{seed}.json')
    write_json(path, dict(locked_local=datetime.now(ZoneInfo('Asia/Shanghai')).isoformat(),
        source_sha256=sha(__file__), parent_protocol_sha256=sha(PARENT/'protocol.json'),
        parent_seed_json_sha256=records, seeds=list(range(86,116)),
        rules=['covariance', 'positive_covariance'], variants=['legacy','soft_matched'],
        scaling_strengths=[0.,.02], controls=['learning','frozen'], stages=STAGES,
        train_per_class=32, test_per_class=64, ticks=128, feature_ticks=[16,80],
        feature_neurons=[8,16], background=.12, background_trial_sd=.16,
        cue_amplitude=.4, cue_log_amplitude_sd=.25, observation_noise_sd=.01,
        noise_seed_base=620261210, ridge_penalty=.1,
        selection_history='Exploratory assay designed after viewing the 30-seed synaptic endpoint summary; locked before any new trial responses were generated. No confirmatory p values.',
        decoder='Train-only feature centering and sample-SD scaling; balanced +/-1 targets; solve ridge objective mean squared error + 0.1 * squared coefficient norm; unpenalized intercept. Threshold zero.',
        design='Independent train/test RNG streams for each seed. Common trials/noise across all variants and stages within seed. Refit decoder at each stage and additionally freeze the post-acquisition decoder for transfer. No test labels used in fitting or hyperparameter selection.',
        scope='Cue identity decoding conditional on fixed wiring and the chosen artificial observation/input noise. This is not reward accuracy, learning efficiency, biological behavior, or catastrophic-forgetting evidence.'))


def load_protocol():
    p = json.loads((OUT/'protocol.json').read_text())
    assert p['source_sha256'] == sha(__file__)
    assert p['parent_protocol_sha256'] == sha(PARENT/'protocol.json')
    for seed, digest in p['parent_seed_json_sha256'].items():
        assert sha(PARENT/f'seed_{seed}.json') == digest
    return p


def trials(seed, split, p):
    rng = np.random.default_rng(np.random.SeedSequence([p['noise_seed_base'], seed, split]))
    n = p['train_per_class'] if split == 0 else p['test_per_class']
    y = np.repeat(np.array([-1.,1.]), n)
    sources = np.r_[np.arange(8),np.arange(24,32)]
    drive = np.zeros((len(y),p['ticks'],32))
    background = np.maximum(0.,p['background']+p['background_trial_sd']*rng.normal(size=(len(y),16)))
    drive[:,:,sources] = background[:,None,:]
    amplitudes = p['cue_amplitude'] * np.exp(p['cue_log_amplitude_sd']*rng.normal(size=len(y)) - .5*p['cue_log_amplitude_sd']**2)
    for i, label in enumerate(y):
        group = 0 if label == 1 else 4
        drive[i,16:32,group:group+4] += amplitudes[i]
    obs = rng.normal(0.,p['observation_noise_sd'],(len(y),8))
    return drive, y, obs


@numba.njit(cache=True)
def responses(src,dst,w,drive):
    count,ticks,n = drive.shape
    features = np.zeros((count,8))
    rd,ra = np.exp(-1/4.),np.exp(-1/25.)
    for trial in range(count):
        s,d,a = np.zeros(n),np.zeros(n),np.zeros(n)
        for tick in range(ticks):
            current = np.zeros(n)
            for edge in range(len(src)):
                current[dst[edge]] += w[edge]*s[src[edge]]
            dn = rd*d + (1-rd)*np.tanh(current)
            sn = np.minimum(1.,np.maximum(0.,.7*s + .24*np.tanh(.5*current+.5*dn-.3*a+drive[trial,tick])))
            an = ra*a+(1-ra)*sn
            if 16 <= tick < 80:
                features[trial] += sn[8:16]/64.
            s,d,a = sn,dn,an
    return features


def independent_responses(src,dst,w,drive):
    count,ticks,n = drive.shape
    s,d,a = np.zeros((count,n)),np.zeros((count,n)),np.zeros((count,n))
    features = np.zeros((count,8))
    # Dense NumPy recurrence is independent of the Numba edge loop.
    matrix = np.zeros((n,n))
    np.add.at(matrix,(dst,src),w)
    for tick in range(ticks):
        current = s @ matrix.T
        d = np.exp(-.25)*d+(1-np.exp(-.25))*np.tanh(current)
        s = np.clip(.7*s+.24*np.tanh(.5*current+.5*d-.3*a+drive[:,tick]),0.,1.)
        a = np.exp(-.04)*a+(1-np.exp(-.04))*s
        if 16 <= tick < 80:
            features += s[:,8:16]/64.
    return features


def fit(x,y,penalty):
    mean,scale = x.mean(axis=0),x.std(axis=0,ddof=1)
    scale = np.maximum(scale,1e-12)
    z = (x-mean)/scale
    coefficient = np.linalg.solve(z.T@z/len(y)+penalty*np.eye(z.shape[1]),z.T@y/len(y))
    # Verify via the distinct augmented least-squares formulation.
    design = np.vstack([z,np.sqrt(len(y)*penalty)*np.eye(z.shape[1])])
    target = np.r_[y,np.zeros(z.shape[1])]
    oracle = np.linalg.lstsq(design,target,rcond=None)[0]
    np.testing.assert_allclose(coefficient,oracle,rtol=1e-11,atol=1e-12)
    return mean,scale,coefficient


def score(x,y,model):
    mean,scale,coefficient = model
    margin = ((x-mean)/scale)@coefficient
    accuracy = float(np.mean((margin >= 0)==(y>0)))
    a,b = margin[y>0],margin[y<0]
    pooled = np.sqrt((a.var(ddof=1)+b.var(ddof=1))/2)
    return dict(accuracy=accuracy, margin_dprime=float((a.mean()-b.mean())/max(pooled,1e-12)))


def run():
    p = load_protocol()
    for seed in p['seeds']:
        output = OUT/f'seed_{seed}.json'
        if output.exists():
            record = json.loads(output.read_text())
            assert record['protocol_sha256'] == sha(OUT/'protocol.json')
            assert record['archive_sha256'] == sha(output.with_suffix('.npz'))
            print(f'seed {seed}: verified checkpoint',flush=True)
            continue
        started = time.perf_counter()
        parent = json.loads((PARENT/f'seed_{seed}.json').read_text())
        assert parent['archive_sha256'] == sha(PARENT/parent['archive_file'])
        train,ytrain,etrain = trials(seed,0,p)
        test,ytest,etest = trials(seed,1,p)
        arrays = dict(train_drive=train,test_drive=test,train_labels=ytrain,test_labels=ytest,train_noise=etrain,test_noise=etest)
        records = []
        with np.load(PARENT/parent['archive_file'],allow_pickle=False) as source:
            src,dst = source['fixture__src'],source['fixture__dst']
            for row in parent['runs']:
                if row['variant'] not in p['variants'] or row['control'] not in p['controls']:
                    continue
                idx = row['index']
                features,models = [],[]
                for stage,w in enumerate(source['weight_snapshots'][idx]):
                    xtrain0 = responses(src,dst,w,train)
                    xtest0 = responses(src,dst,w,test)
                    np.testing.assert_allclose(xtrain0,independent_responses(src,dst,w,train),rtol=1e-12,atol=1e-14)
                    np.testing.assert_allclose(xtest0,independent_responses(src,dst,w,test),rtol=1e-12,atol=1e-14)
                    features.append((xtrain0+etrain,xtest0+etest))
                    models.append(fit(features[-1][0],ytrain,p['ridge_penalty']))
                arrays[f'features_{idx}'] = np.concatenate([np.stack([x[0] for x in features]),np.stack([x[1] for x in features])],axis=1)
                arrays[f'models_{idx}'] = np.asarray(models)
                if row['control'] == 'frozen':
                    for stage in range(1,5):
                        np.testing.assert_array_equal(features[0][0],features[stage][0])
                        np.testing.assert_array_equal(features[0][1],features[stage][1])
                records.append(dict(index=idx,seed=seed,rule=row['rule'],variant=row['variant'],strength=row['strength'],control=row['control'],
                    refit=[score(features[k][1],ytest,models[k]) for k in range(5)],
                    acquisition_decoder_transfer=[score(features[k][1],ytest,models[1]) for k in range(5)]))
        np.savez_compressed(output.with_suffix('.npz'),**arrays)
        write_json(output,dict(seed=seed,protocol_sha256=sha(OUT/'protocol.json'),
            archive_sha256=sha(output.with_suffix('.npz')),records=records,
            verification=dict(status='passed',independent_dense_numpy_response_checks=16*5*2,
                independent_augmented_lstsq_decoder_checks=16*5,frozen_exact_stage_checks=8*4*2),elapsed_seconds=time.perf_counter()-started))
        print(f'seed {seed}: 16 conditions, 5 stages, 192 trials each; all response/decoder checks passed; {time.perf_counter()-started:.1f}s',flush=True)


def summarize():
    p = load_protocol()
    rows = []
    for seed in p['seeds']:
        record = json.loads((OUT/f'seed_{seed}.json').read_text())
        assert record['protocol_sha256'] == sha(OUT/'protocol.json')
        assert record['archive_sha256'] == sha(OUT/f'seed_{seed}.npz')
        assert record['verification']['status'] == 'passed'
        rows.extend(record['records'])
    groups = []
    for rule,strength,variant,control in itertools.product(p['rules'],p['scaling_strengths'],p['variants'],p['controls']):
        selected = sorted([r for r in rows if (r['rule'],r['strength'],r['variant'],r['control'])==(rule,strength,variant,control)],key=lambda r:r['seed'])
        assert [r['seed'] for r in selected] == p['seeds']
        group = dict(rule=rule,strength=strength,variant=variant,control=control,n=30)
        for decoder in ['refit','acquisition_decoder_transfer']:
            values = np.array([[s['accuracy'] for s in r[decoder]] for r in selected])
            group[decoder] = dict(mean=values.mean(axis=0).tolist(),q1=np.quantile(values,.25,axis=0).tolist(),median=np.median(values,axis=0).tolist(),q3=np.quantile(values,.75,axis=0).tolist(),seed_accuracy=values.tolist())
        groups.append(group)
    write_json(OUT/'summary.json',dict(protocol_sha256=sha(OUT/'protocol.json'),scope=p['scope'],groups=groups,
        verification=dict(status='passed',conditions=480,stages=2400,trials=460800,trial_ticks=58982400,independent_response_checks=4800,independent_decoder_checks=2400)))
    lines=['# Exploratory noisy A/B cue decoder','',p['selection_history'],'',p['scope'],'',
        '64 balanced training trials and 128 independent balanced test trials per seed. Train-only standardized ridge decoder, fixed penalty 0.1. Entries are seed mean percent correct; acquisition decoder is trained once after acquisition and fixed at all other stages. Frozen controls have exactly identical stage features. No confirmatory significance tests.','',
        '| Rule | Scaling | Variant | Control | Refit acquired | Fixed acquired | Fixed reversed | Fixed cued retention | Fixed final |',
        '|---|---:|---|---|---:|---:|---:|---:|---:|']
    for g in groups:
        t=g['acquisition_decoder_transfer']['mean']
        lines.append(f"| {g['rule']} | {g['strength']} | {g['variant']} | {g['control']} | {100*g['refit']['mean'][1]:.2f} | {100*t[1]:.2f} | {100*t[2]:.2f} | {100*t[3]:.2f} | {100*t[4]:.2f} |")
    (OUT/'REPORT.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    print(json.dumps(dict(status='passed',conditions=len(rows),groups=len(groups)),indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action',choices=['lock','run','summarize'])
    {'lock':lock,'run':run,'summarize':summarize}[parser.parse_args().action]()
