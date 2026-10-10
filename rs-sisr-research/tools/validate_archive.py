"""Verify this archive; --refresh explicitly regenerates its hash manifest."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import sys

MANIFEST = 'archive_manifest_sha256.csv'
PROHIBITED = {'.pth', '.pt', '.ckpt', '.state', '.safetensors', '.onnx', '.zip',
              '.7z', '.rar', '.exe', '.dll', '.pyd', '.so', '.npy', '.npz',
              '.h5', '.hdf5', '.tif', '.tiff', '.mp4', '.avi', '.docx', '.pptx'}


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def files(root: Path):
    for path in sorted(root.rglob('*')):
        if not path.is_file():
            continue
        rel = path.relative_to(root)
        if any(part in {'.git', '__pycache__', '.pytest_cache'} for part in rel.parts):
            continue
        if rel.as_posix() != MANIFEST:
            yield path, rel.as_posix()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--refresh', action='store_true')
    args = parser.parse_args()
    root = Path(__file__).resolve().parents[1]
    manifest = root / MANIFEST
    current = list(files(root))
    issues = []
    for path, rel in current:
        if path.stat().st_size > 10 * 1024 * 1024:
            issues.append(f'oversized:{rel}')
        if path.suffix.lower() in PROHIBITED:
            issues.append(f'local_only_binary:{rel}')
        if path.name == '.git':
            issues.append(f'nonportable_git_pointer:{rel}')
    if args.refresh and not issues:
        with manifest.open('w', encoding='utf-8-sig', newline='') as stream:
            writer = csv.DictWriter(stream, fieldnames=['archive_path', 'bytes', 'sha256'])
            writer.writeheader()
            for path, rel in current:
                writer.writerow({'archive_path': rel, 'bytes': path.stat().st_size,
                                 'sha256': sha256(path)})
    if not manifest.exists():
        issues.append('missing_manifest: use --refresh for a new or intentionally modified archive')
        expected = {}
    else:
        with manifest.open(encoding='utf-8-sig', newline='') as stream:
            expected = {row['archive_path']: row for row in csv.DictReader(stream)}
    actual = {rel: path for path, rel in current}
    for rel in sorted(expected.keys() - actual.keys()):
        issues.append(f'missing:{rel}')
    for rel in sorted(actual.keys() - expected.keys()):
        issues.append(f'not_in_manifest:{rel}')
    for rel in sorted(expected.keys() & actual.keys()):
        path = actual[rel]
        if str(path.stat().st_size) != expected[rel]['bytes'] or sha256(path) != expected[rel]['sha256']:
            issues.append(f'changed:{rel}')
    result = {'status': 'PASS' if not issues else 'FAIL', 'files_excluding_manifest': len(current),
              'bytes_excluding_manifest': sum(path.stat().st_size for path, _ in current),
              'manifest': str(manifest), 'issues': issues}
    print(json.dumps(result, ensure_ascii=False, indent=2))
    return 0 if not issues else 1


if __name__ == '__main__':
    sys.exit(main())
