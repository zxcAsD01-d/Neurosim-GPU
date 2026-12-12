"""Independent vectorized check of closed-loop and yoked updates for two graphs.

Run from this folder: python verify_yoked.py. One graph per family
is fixed in code. The two original rules and both cross-replays evolve in
parallel; no trajectory or neural-transition functions are imported.
"""
from pathlib import Path
import json
import numpy as np


ROOT = Path(__file__).resolve().parent


def verify(family, graph=7):
    key = f'{family}-{graph:02}'
    seeds = json.loads((ROOT/'evidence'/f'{key}.json').read_text())['spec']['input_seeds']
    with np.load(ROOT/'evidence'/f'{key}.npz') as data:
        src, dst = data['src'], data['dst']
        w = np.repeat(data['initial'], 8, axis=0)
        closed = data['weights'].reshape(4, 2, 2, 3, 5, -1)[:, :, :, 2]
    with np.load(ROOT/'yoked'/f'{key}.npz') as data:
        expected = np.concatenate([closed, data['cross_weights']], axis=2).reshape(32, 5, -1)
    offsets = (dst + 32*np.arange(32)[:, None]).ravel()
    fixed_sign = np.sign(w)
    s, d, a, q, p, post = np.zeros((6, 32, 32))
    c, eligibility = 0.5, np.zeros_like(w)
    rate = np.tile(np.repeat([0.2, 0.4008063195081741], 4), 4)[:, None]
    # row order per rate: closed additive, closed soft, soft on A, additive on S
    soft = np.tile([False, True, True, False], 8)[:, None]
    schedule_index = 4*(np.arange(32)//4) + np.arange(32)%2
    rd, ra, re, rq, rt = np.exp(-1/np.array([4., 25., 32., 256., 64.]))
    noise = np.zeros((4, 16))
    z = np.stack([np.random.default_rng(seed+40000).standard_normal((15872, 16)) for seed in seeds])
    end = [512, 5120, 9728, 12800, 15872]
    max_error = 0.
    for tick in range(end[-1]):
        noise = .95*noise + np.sqrt(1-.95**2)*z[:, tick]
        drive = np.zeros_like(s)
        background = np.repeat(np.maximum(0., .12*(1 + .5*noise)), 8, axis=0)
        drive[:, :8], drive[:, 24:] = background[:, :8], background[:, 8:]
        episode, t = divmod(tick-512, 128)
        if 0 <= episode < 96 and 16 <= t < 32:
            first = 4*(episode % 2)
            drive[:, first:first+4] += .4
        dendrite = np.zeros(32)
        if 0 <= episode < 72 and 20 <= t < 36:
            drive[:, 8:24] += .18
            dendrite[8:24] = .3
        outcome = 0
        if 0 <= episode < 72 and t == 64:
            outcome = (-1)**(episode%2 + episode//36)
        x = np.bincount(offsets, weights=(w*s[:, src]).ravel(), minlength=1024).reshape(32, 32)
        d = rd*d + (1-rd)*np.tanh(x+dendrite)
        sn = np.clip(.7*s+.24*np.tanh(.5*x+.5*d-.3*a+drive), 0, 1)
        a = ra*a+(1-ra)*sn
        factor = np.maximum(0, d)
        eligibility = re*eligibility+(1-re)*(s-p)[:, src]*(factor-post)[:, dst]
        p = rt*p+(1-rt)*s
        post = rt*post+(1-rt)*factor
        c = .8*c + (0.1 if outcome == 0 else .9 if outcome == 1 else 0.)
        s = sn
        q = rq*q+(1-rq)*s
        if tick >= 512:
            delta = rate*(c/(.5+c)-.5)*np.where(dst < 16, 1, -1)*eligibility
            frac = np.abs(w)*5
            atten = np.where(delta >= 0, 1-frac, frac)
            new = fixed_sign*np.clip(np.abs(w)+np.where(soft, atten*delta, delta), 0, .2)
            mult = np.exp(np.clip(.02*(.04-q[schedule_index]), -.002, .002))
            w = np.where(new > 0, np.minimum(new*mult[:, dst], .2), new)
        if tick+1 in end:
            match = expected[:, end.index(tick+1)]
            np.testing.assert_allclose(w, match, rtol=0, atol=5e-12)
            max_error = max(max_error, np.max(np.abs(w-match)))
    return float(max_error)


if __name__ == '__main__':
    print(json.dumps({family: verify(family) for family in ('dense', 'sparse')}, indent=2))
