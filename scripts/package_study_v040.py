"""Package the v0.4.0 study from its audited inventory, not a directory glob."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
import zipfile


ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper/local_plasticity_v040'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('destination', type=Path)
    args = parser.parse_args()
    out = args.destination.resolve()
    out.mkdir(parents=True, exist_ok=False)
    subprocess.run([sys.executable, str(PAPER / 'audit.py'), '--hashes-only'], check=True)
    subprocess.run([sys.executable, str(ROOT / 'scripts/check_distribution.py')], check=True)
    source = out / 'neurosim-gpu-v0.4.0-arxiv-source.zip'
    manifest = json.loads((PAPER / 'SOURCE_MANIFEST.json').read_text(encoding='utf-8'))
    members = sorted([r['path'] for r in manifest['files']] + ['SOURCE_MANIFEST.json'])
    with zipfile.ZipFile(source, 'x') as archive:
        for name in members:
            item = zipfile.ZipInfo(name, (2026, 12, 13, 0, 0, 0))
            item.create_system = 3
            item.external_attr = 0o100644 << 16
            archive.writestr(item, (PAPER / name).read_bytes(), compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
    with zipfile.ZipFile(source) as archive:
        if archive.testzip() or len(set(archive.namelist())) != len(members):
            raise ValueError('Archive check failed')
    pdf = out / 'neurosim-gpu-v0.4.0-manuscript.pdf'
    shutil.copyfile(PAPER.with_suffix('.pdf'), pdf)
    record = json.loads((ROOT / 'docs/releases/v0.4.0-verification.json').read_text())
    if digest(pdf) != record['pdf_sha256'] or digest(PAPER / 'SOURCE_MANIFEST.json') != record['inventory_sha256']:
        raise ValueError('Study changed after verification')
    record['source_zip_sha256'] = digest(source)
    (out / 'verification.json').write_text(json.dumps(record, indent=2)+'\n', encoding='utf-8', newline='\n')
    for file in ('neurosim_gpu-0.4.0-py3-none-any.whl', 'neurosim_gpu-0.4.0.tar.gz'):
        shutil.copyfile(ROOT / 'dist' / file, out / file)
    checks = ''.join(f'{digest(p)}  {p.name}\n' for p in sorted(out.iterdir()))
    (out / 'SHA256SUMS.txt').write_text(checks, encoding='utf-8', newline='\n')
    print(checks)


if __name__ == '__main__':
    main()
