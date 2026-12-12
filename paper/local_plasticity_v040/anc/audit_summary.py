"""Check compact summaries; raw endpoints and decoder features are not included."""
from pathlib import Path
import hashlib,json,math,sys
import numpy as np
ROOT=Path(__file__).resolve().parent
def load(p):return json.loads(p.read_text(encoding='utf8'))
def same(a,b):np.testing.assert_allclose(a,b,rtol=2e-11,atol=2e-14)
def adjust(ps):
    # Independent, direct closed-form Holm adjustment.
    order=sorted(range(len(ps)),key=lambda i:ps[i]); out=[0.]*len(ps)
    for pos,idx in enumerate(order):
        out[idx]=min(1.,max((len(ps)-j)*ps[order[j]] for j in range(pos+1)))
    return out

def exact_signed_rank(diff):
    x=np.asarray(diff); x=x[x!=0]; n=len(x)
    absolute=np.abs(x); order=np.argsort(absolute)
    assert len(set(absolute))==n, 'Tie requires separate handling'
    ranks=np.empty(n,dtype=int); ranks[order]=np.arange(1,n+1)
    observed=min(int(ranks[x>0].sum()),int(ranks[x<0].sum()))
    # Exact generating polynomial prod(1+z^rank), independent of SciPy.
    counts=[1]
    for rank in range(1,n+1):
        next_counts=counts+[0]*rank
        for i,v in enumerate(counts): next_counts[i+rank]+=v
        counts=next_counts
    return min(1.,2*sum(counts[:observed+1])/2**n)


def main():
    m=load(ROOT/'ANCILLARY_MANIFEST.json')
    for row in m['files']:
        assert hashlib.sha256((ROOT/row['path']).read_bytes()).hexdigest()==row['sha256'],row['path']
    ext=ROOT/'results/extensions/dose_match_30seed_20261210'
    protocol=load(ext/'protocol.json');statistics=load(ext/'statistics.json')
    assert hashlib.sha256((ext/'protocol.json').read_bytes()).hexdigest()==statistics['protocol_sha256']
    records=[]
    for seed in protocol['study']['seeds']:
        r=load(ext/f'seed_{seed}.json')
        assert r['protocol_sha256']==statistics['protocol_sha256']
        records+=r['runs']
    ps=[];signs=[];deltas=[]
    for t in statistics['comparisons']:
        def values(variant):
            rows=sorted([r for r in records if r['rule']==t['rule'] and r['strength']==t['scaling_strength'] and r['control']=='learning' and r['variant']==variant],key=lambda r:r['seed'])
            assert [r['seed'] for r in rows]==protocol['study']['seeds']
            return np.array([r['metrics'][t['endpoint']] for r in rows])
        delta=values('soft_matched')-values('legacy');same(delta,t['differences'])
        p=exact_signed_rank(delta);n=int(np.count_nonzero(delta));k=min(int(np.count_nonzero(delta>0)),int(np.count_nonzero(delta<0)))
        sign=min(1.,2*sum(math.comb(n,j) for j in range(k+1))/2**n)
        same(p,t['wilcoxon_p']);same(sign,t['sign_test_p'])
        ps.append(p);signs.append(sign);deltas.append(delta)
    same(adjust(ps),[t['wilcoxon_p_holm'] for t in statistics['comparisons']])
    same(adjust(signs),[t['sign_test_p_holm'] for t in statistics['comparisons']])
    draws=np.random.default_rng(20261210).integers(0,30,size=(10000,30))
    for t,delta in zip(statistics['comparisons'],deltas):same(np.quantile(delta[draws].mean(axis=1),[.025,.975]),t['bootstrap_mean_difference_95pct'])
    report=dict(status='passed',archived_trajectory_records=len(records),paired_comparisons=len(deltas),holm_families=2,bootstrap_intervals=len(deltas),limitation='Summary-value statistical check only. Raw probe endpoint audit, SVD decoder refits and complete simulation regeneration need the separate full archive.')
    (ROOT/'summary_audit_result.json').write_text(json.dumps(report,indent=2)+chr(10),encoding='utf8');print(json.dumps(report,indent=2))
if __name__=='__main__':main()
