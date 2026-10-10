"""Build a read-only source archive; never changes the original research files."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
from collections import Counter

TEXT = {'.py', '.pyi', '.md', '.rst', '.txt', '.tex', '.bib', '.cls', '.bst',
        '.sty', '.yaml', '.yml', '.json', '.jsonl', '.csv', '.tsv', '.toml',
        '.ini', '.cfg', '.sh', '.bat', '.ps1', '.m', '.cpp', '.cc', '.c', '.h',
        '.hpp', '.cu', '.cuh', '.cmake', '.ipynb', '.html', '.css', '.js',
        '.ts', '.tsx', '.jsx', '.xml', '.eps', '.svg', '.log', '.patch', '.diff'}
NAMES = {'license', 'copying', 'notice', 'authors', 'version', 'makefile',
         'dockerfile', '.gitignore', '.gitattributes', 'cmakelists.txt'}
MEDIA = {'.png', '.jpg', '.jpeg', '.pdf', '.docx', '.pptx'}
SKIP_DIRS = {'.git', '__pycache__', '.pytest_cache', '.mypy_cache', '.ruff_cache',
             'node_modules', '.venv', 'venv', 'env', 'site-packages', 'tmp',
             'build', 'dist', '.idea', '.vscode', '.aws', '.ssh', '.codex', '.agents'}
SENSITIVE = {'.env', 'credentials', 'credentials.json', 'id_rsa', 'id_ed25519'}


def digest(path: Path) -> str:
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8-sig', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def build(workspace: Path, output: Path) -> None:
    # Windows copies contain deeply nested worktrees; use extended-length paths.
    display_workspace, display_output = str(workspace), str(output)
    if os.name == 'nt':
        workspace = Path('\\\\?\\' + str(workspace))
        output = Path('\\\\?\\' + str(output))
    repo = output / 'rs-sisr-research'
    local = output / 'local_only'
    repo.mkdir(parents=True, exist_ok=True)
    local.mkdir(parents=True, exist_ok=True)
    handoff = workspace / 'handoff/单帧遥感超分_学习与研究交接包_20261004'
    filled = handoff / '交接包1007'
    refs = filled / '04_code_参考代码'
    copied, excluded, errors, versions = [], [], [], []
    limit = 10 * 1024 * 1024  # Archive policy, not a statement about GitHub limits.

    def origin(path: Path) -> str:
        try:
            return path.relative_to(workspace).as_posix()
        except ValueError:
            return str(path)

    def omit(path: Path, reason: str, directory: bool = False) -> None:
        try:
            size = '' if directory else path.stat().st_size
        except OSError:
            size = ''
        excluded.append({'source': origin(path), 'kind': 'directory' if directory else 'file',
                         'bytes': size, 'reason': reason})

    def copy_file(path: Path, relative: str, allow_media: bool = False) -> None:
        if path.is_symlink():
            omit(path, 'symlink_not_followed')
            return
        try:
            size = path.stat().st_size
            suffix = path.suffix.lower()
            name = path.name.lower()
            if name in SENSITIVE or name.startswith('.env.') or suffix in {'.pem', '.key', '.p12'}:
                omit(path, 'credential_or_key_file')
                return
            if name == '.git':
                omit(path, 'git_worktree_pointer_not_portable')
                return
            if size > limit:
                omit(path, 'larger_than_archive_10MiB_policy')
                return
            allowed = suffix in TEXT or name in NAMES
            allowed = allowed or (allow_media and suffix in MEDIA)
            if not allowed:
                omit(path, 'binary_dataset_weight_or_generated_media')
                return
            target = repo / relative
            target.resolve().relative_to(repo.resolve())
            if target.exists() and digest(target) != digest(path):
                raise RuntimeError(f'Output collision with different content: {relative}')
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, target)
            copied.append({'source': origin(path), 'archive_path': relative.replace('\\', '/'),
                           'bytes': size, 'sha256': digest(target)})
        except (OSError, RuntimeError) as error:
            errors.append({'source': origin(path), 'error': str(error)})

    def copy_tree(source: Path, prefix: str, allow_media: bool = False,
                  stop_repos: set[Path] | None = None) -> None:
        if not source.exists():
            errors.append({'source': origin(source), 'error': 'source_missing'})
            return
        stop_repos = stop_repos or set()
        def walk_error(error):
            errors.append({'source': str(error.filename), 'error': str(error)})
        for base, dirs, files in os.walk(source, followlinks=False, onerror=walk_error):
            base = Path(base)
            keep = []
            for directory in sorted(dirs):
                child = base / directory
                if child in stop_repos:
                    continue  # Archived separately as a named code snapshot.
                if directory in SKIP_DIRS or directory.endswith('-worktrees') or child.is_symlink():
                    omit(child, 'cache_build_dependency_or_nested_snapshot_directory', True)
                else:
                    keep.append(directory)
            dirs[:] = keep
            for filename in sorted(files):
                path = base / filename
                copy_file(path, f'{prefix}/{path.relative_to(source).as_posix()}', allow_media)

    # Current working copy, explicit provenance instead of claiming final reproduction.
    current = refs / 'ours-paper-staging-20260808'
    copy_tree(current, 'code/current')
    versions.append({'id': 'current-working-copy', 'archive_path': 'code/current',
                     'source': origin(current), 'role': 'current_working_candidate'})
    # Detect each preserved EFMSR source snapshot; avoid recursively nesting other snapshots.
    snapshots = []
    for family in ['EFMSR-codeandpaper', 'EFMSR-paper-staging-20260808-worktrees']:
        family_root = refs / family
        for base, dirs, files in os.walk(family_root, followlinks=False):
            dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
            base = Path(base)
            if (base / 'basicsr/archs/efmsr_arch.py').is_file():
                snapshots.append(base)
    seen_names = Counter()
    for snapshot in sorted(snapshots):
        name = snapshot.name
        seen_names[name] += 1
        if seen_names[name] > 1:
            name += f'-copy{seen_names[name]}'
        prefix = f'code/history/{name}'
        copy_tree(snapshot, prefix, stop_repos=set(snapshots) - {snapshot})
        readme = snapshot / 'README.md'
        text = readme.read_text(encoding='utf-8-sig', errors='replace') if readme.exists() else ''
        commits = list(dict.fromkeys(re.findall(r'\b[0-9a-f]{40}\b', text)))
        versions.append({'id': name, 'archive_path': prefix, 'source': origin(snapshot),
                         'role': 'historical_snapshot', 'readme_commit_mentions': commits})
    # Other baselines/dependencies and earlier frequency/Mamba directions.
    for source in sorted(refs.iterdir()):
        if not source.is_dir() or source.name in {
                'ours-paper-staging-20260808', 'EFMSR-codeandpaper',
                'EFMSR-paper-staging-20260808-worktrees', 'ideation'}:
            continue
        copy_tree(source, f'code/references/{source.name}')
    copy_tree(refs / 'ideation', 'research/ideation')
    copy_tree(workspace / 'work', 'research/innovation_runs')
    copy_tree(workspace / 'docs', 'research/designs_and_plans')
    for path in sorted(workspace.iterdir()):
        if path.is_file() and path.suffix.lower() in {'.md', '.json', '.csv'}:
            copy_file(path, f'research/workspace_records/{path.name}')
    copy_tree(workspace / 'scripts', 'tools/workspace_scripts')
    copy_tree(workspace / 'tests', 'tools/workspace_tests')
    copy_file(workspace / 'build_sr_qualitative_comparisons.py', 'tools/build_sr_qualitative_comparisons.py')
    copy_tree(filled / '05_auxiliary_scripts_辅助评价指标脚本', 'tools/handoff_scripts')
    for path in sorted(filled.iterdir()):
        if path.is_file() and path.name != 'file_manifest_sha256.csv':
            copy_file(path, f'docs/handoff_20261007/{path.name}')

    paper_root = workspace / 'submission_packages/EBSFFormer/EBSFFormer_20260909_author_revision'
    copy_tree(paper_root / 'EBSFFormer_source', 'papers/current/source', allow_media=True)
    for name in ['README.md', 'AUTHOR_INFORMATION.md', 'RS_MDPI_citation_replacement_candidates.md']:
        path = paper_root / name
        if path.exists():
            copy_file(path, f'papers/current/submission_notes/{name}')
    # Keep PDFs, archives, draft Word files and raw figure outputs at their original paths.
    for path in sorted(paper_root.iterdir()):
        if path.is_file() and path.suffix.lower() not in {'.md', '.json'}:
            omit(path, 'compiled_submission_or_archive_local_only')
    copy_tree(workspace / 'RemoteSensing_MDPI_template', 'papers/templates')
    copy_tree(workspace / '.codex-paper-draft', 'papers/history/chinese_draft')
    copy_tree(workspace / 'EBSFFormer_JSTARS_figures', 'papers/history/figure_working_sources')
    copy_tree(workspace / 'figures', 'experiments/figure_metadata')

    for source in [handoff / '01_data_数据集合集', filled / '03_paper_参考论文']:
        omit(source, 'dataset_or_reference_pdf_library_local_only', True)
    # Large local trees stay in place. Archive only scripts/metadata for the data protocol.
    data_root = handoff / '01_data_数据集合集'
    count = 0
    sizes = 0
    for base, dirs, files in os.walk(data_root, followlinks=False):
        dirs[:] = [d for d in dirs if d not in SKIP_DIRS]
        for filename in files:
            path = Path(base) / filename
            try:
                count += 1
                sizes += path.stat().st_size
                if path.suffix.lower() in {'.m', '.py', '.md', '.yml', '.yaml', '.csv', '.json', '.txt'}:
                    copy_file(path, f'data_protocol/{path.relative_to(data_root).as_posix()}')
            except OSError as error:
                errors.append({'source': origin(path), 'error': str(error)})

    # Document available git pointer metadata without following or copying .git.
    git_sources = []
    for snapshot in [current] + snapshots:
        git_path = snapshot / '.git'
        if git_path.is_file():
            pointer = git_path.read_text(encoding='utf-8', errors='replace').strip()
            target = pointer.removeprefix('gitdir: ').strip()
            git_sources.append({'source': origin(snapshot), 'git_pointer': pointer,
                                'target_exists': Path(target).exists()})

    write_csv(local / 'source_to_archive.csv', copied,
              ['source', 'archive_path', 'bytes', 'sha256'])
    write_csv(local / 'excluded_files_and_directories.csv', excluded,
              ['source', 'kind', 'bytes', 'reason'])
    write_csv(local / 'read_errors.csv', errors, ['source', 'error'])
    (local / 'git_pointer_status.json').write_text(json.dumps(git_sources, ensure_ascii=False, indent=2), encoding='utf-8')
    (repo / 'docs').mkdir(exist_ok=True)
    (repo / 'docs/version_inventory.json').write_text(json.dumps(versions, ensure_ascii=False, indent=2), encoding='utf-8')
    report = {'workspace': display_workspace,
              'github_folder': str(Path(display_output) / 'rs-sisr-research'),
              'local_only_folder': str(Path(display_output) / 'local_only'),
              'copied_files': len(copied), 'copied_bytes': sum(row['bytes'] for row in copied),
              'code_snapshots_including_current': len(versions), 'excluded_entries': len(excluded),
              'errors': len(errors), 'local_dataset_files': count, 'local_dataset_bytes': sizes,
              'archive_policy_file_limit_bytes': limit, 'original_files_changed': False,
              'uploaded': False, 'git_history_reconstructed': False}
    (local / 'build_report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--workspace', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    build(args.workspace.resolve(), args.output.resolve())
