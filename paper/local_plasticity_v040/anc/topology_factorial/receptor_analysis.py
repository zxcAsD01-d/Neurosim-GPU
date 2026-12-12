"""Describe receptor strata using saved topology observations."""
import argparse
import json
from pathlib import Path
import numpy as np


def summarize(evidence):
    rows = {}
    for path in sorted(evidence.glob('*.npz')):
        family = path.stem.split('-')[0]
        with np.load(path) as data:
            initial, final = data['initial'], data['weights'][:, :, 4, :]
            change = np.abs(np.abs(final) - np.abs(initial[:, None, :]))
            at_cap = np.isclose(np.abs(final), .2, rtol=0, atol=1e-12)
            by_receptor = []
            for first in (8, 16):
                mask = ((data['src'] >= 24) & (data['src'] < 28) &
                        (data['dst'] >= first) & (data['dst'] < first + 8))
                assert mask.sum() == (16 if family == 'sparse' else 32)
                g = change[:, :, mask].mean(axis=(0, 2)).reshape(2, 2, 3)
                frac = at_cap[:, :, mask].mean(axis=(0, 2)).reshape(2, 2, 3)
                by_receptor.append((g[:, 1] - g[:, 0], frac))
        rows.setdefault(family, []).append(by_receptor)
    result = {}
    for family, records in rows.items():
        assert len(records) == 16
        result[family] = {}
        for j, receptor in enumerate(('D1-like', 'D2-like')):
            values = np.array([x[j][0] for x in records]); caps = np.array([x[j][1] for x in records])
            result[family][receptor] = dict(soft_minus_additive=values.mean(axis=0).tolist(),
                wires_positive=(values > 0).sum(axis=0).tolist(), wires_negative=(values < 0).sum(axis=0).tolist(),
                final_cap_fraction=caps.mean(axis=0).tolist())
    return result


if __name__ == '__main__':
    ap = argparse.ArgumentParser(); ap.add_argument('evidence', type=Path); ap.add_argument('output', type=Path)
    args = ap.parse_args(); args.output.write_text(json.dumps(summarize(args.evidence), indent=2) + '\n', encoding='utf-8')

