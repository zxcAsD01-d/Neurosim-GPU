"""Validate and recalculate the saved-observation analyses without writes."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def validate_files(root):
    manifest = json.loads((root / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    files = set()
    for row in manifest['files']:
        name = row['path']
        path = (root / name).resolve()
        if not path.is_relative_to(root.resolve()) or name in files:
            raise ValueError(f'Unexpected or duplicate manifest path: {name}')
        if not path.is_file() or path.stat().st_size != row['bytes'] or digest(path) != row['sha256']:
            raise ValueError(f'Study file differs from the recorded bytes: {name}')
        files.add(name)
    return sorted(files)


def validate_design(ext):
    evidence = ext / 'evidence'
    plan = json.loads((evidence / 'protocol.json').read_text())
    replay = json.loads((ext / 'yoked_design.json').read_text())
    if digest(evidence / 'protocol.json') != replay['original_protocol_sha256']:
        raise ValueError('The wiring protocol differs from the schedule replay input')
    if digest(ext / 'topology_factorial.py') != plan['driver_sha256'] or digest(ext / 'yoked_scaling.py') != replay['driver_sha256']:
        raise ValueError('A frozen simulation driver changed')
    expected = {f'{family}-{j:02d}' for family in ('dense', 'sparse') for j in range(16)}
    names = [f"{s['family']}-{s['graph']:02d}" for s in plan['topologies']]
    if len(names) != len(expected) or set(names) != expected:
        raise ValueError('The wiring protocol must have 16 distinct wirings of each family')
    for folder in [evidence, ext / 'yoked']:
        if {p.stem for p in folder.glob('*.npz')} != expected:
            raise ValueError(f'Missing or extra array archives: {folder.name}')
    seeds = [seed for spec in plan['topologies'] for seed in spec['input_seeds']]
    if len(seeds) != 128 or len(set(seeds)) != 128 or any(len(s['input_seeds']) != 4 for s in plan['topologies']):
        raise ValueError('Expected four distinct weight/input seeds per wiring, with no reuse')


def compare(actual, expected, label='result'):
    """Allow only floating point roundoff across supported BLAS implementations."""
    import math
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or actual.keys() != expected.keys():
            raise ValueError(f'Key mismatch at {label}')
        for key in expected:
            compare(actual[key], expected[key], f'{label}.{key}')
    elif isinstance(expected, list):
        if not isinstance(actual, list) or len(actual) != len(expected):
            raise ValueError(f'Size mismatch at {label}')
        for i, (a, b) in enumerate(zip(actual, expected)):
            compare(a, b, f'{label}[{i}]')
    elif isinstance(expected, float):
        if type(actual) not in (float, int) or not math.isfinite(actual) or not math.isclose(actual, expected, abs_tol=2e-15, rel_tol=1e-11):
            raise ValueError(f'Numerical mismatch at {label}')
    elif type(actual) is not type(expected) or actual != expected:
        raise ValueError(f'Value mismatch at {label}')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hashes-only', action='store_true', help='No scientific dependencies needed')
    parser.add_argument('--replay', action='store_true', help='Also verify 64 trajectories using NumPy')
    args = parser.parse_args()
    if args.hashes_only and args.replay:
        parser.error('Choose one verification level')
    if not __debug__:
        parser.error('Run without -O: the frozen validation scripts require assertions')
    paths = validate_files(ROOT)
    ext = ROOT / 'anc/topology_factorial'
    validate_design(ext)
    print(f'Verified {len(paths)} source and evidence files', flush=True)
    if args.hashes_only:
        return
    with TemporaryDirectory() as tmp:
        # The legacy reference checker writes its result alongside its inputs.
        # Give it an isolated copy of all archived inputs, never the source tree.
        import shutil
        audit = Path(tmp) / 'anc'
        shutil.copytree(ROOT / 'anc', audit)
        subprocess.run([sys.executable, '-B', 'audit_summary.py'], cwd=audit, check=True)
        for script, reference, cli in (
            ('analyze_topology.py', 'topology_statistics.json', ['evidence', '--output']),
            ('receptor_analysis.py', 'receptor_summary.json', ['evidence']),
            ('yoked_scaling.py', 'yoked_summary.json', ['--output']),
        ):
            out = Path(tmp) / reference
            subprocess.run([sys.executable, '-B', script, *cli, str(out)], cwd=ext, check=True)
            compare(json.loads(out.read_text()), json.loads((ext / reference).read_text()), reference)
        if args.replay:
            subprocess.run([sys.executable, '-B', 'verify_yoked.py'], cwd=ext, check=True)
    print('Reference, topology, receptor and shared-schedule audits passed.')


if __name__ == '__main__':
    main()
