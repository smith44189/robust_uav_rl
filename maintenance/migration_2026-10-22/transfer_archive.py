"""Copy the complete research folder and verify it, without removing source files.

Only Python's standard library is required. Run --help for the two commands.
The copy includes ignored files and .git; a normal Git clone does not.
"""
import argparse
import csv
import hashlib
import json
import os
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path, PurePosixPath

ARCHIVE_NAME = 'robust_uav_rl_full_2026-10-22'
MARKER_KIND = 'robust_uav_rl_full_copy_v1'
MARGIN_BYTES = 512 * 1024**2


def scan(root):
    entries = {}
    folders = [root]
    while folders:
        folder = folders.pop()
        with os.scandir(folder) as children:
            for item in children:
                st = item.stat(follow_symlinks=False)
                if item.is_symlink() or getattr(st, 'st_file_attributes', 0) & 0x400:
                    raise RuntimeError('Link/junction requires separate review: ' + item.path)
                if item.is_dir(follow_symlinks=False):
                    folders.append(Path(item.path))
                elif item.is_file(follow_symlinks=False):
                    rel = Path(item.path).relative_to(root).as_posix()
                    entries[rel] = (st.st_size, st.st_mtime_ns)
    return entries


def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as fh:
        for block in iter(lambda: fh.read(1024 * 1024), b''):
            result.update(block)
    return result.hexdigest()


def inside(path, root):
    try:
        path.relative_to(root)
        return True
    except ValueError:
        return False


def payload_path(root, relative):
    posix = PurePosixPath(relative)
    if posix.is_absolute() or '..' in posix.parts or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe manifest path: ' + relative)
    target = root.joinpath(*posix.parts)
    if not inside(target.resolve(), root.resolve()):
        raise ValueError('Path leaves payload: ' + relative)
    return target


def copy_file(source, payload, relative, expected, resume):
    src = source / relative
    dst = payload_path(payload, relative)
    try:
        before = src.stat()
        if (before.st_size, before.st_mtime_ns) != expected:
            raise RuntimeError('Source changed since initial scan')
        if resume and dst.is_file() and dst.stat().st_size == expected[0]:
            src_hash = digest(src)
            dst_hash = digest(dst)
            if src_hash == dst_hash:
                after = src.stat()
                if (after.st_size, after.st_mtime_ns) != expected:
                    raise RuntimeError('Source changed during verification')
                return relative, expected[0], src_hash, 'verified_existing', ''
        dst.parent.mkdir(parents=True, exist_ok=True)
        src_hash = hashlib.sha256()
        with src.open('rb') as reader, dst.open('wb') as writer:
            for block in iter(lambda: reader.read(1024 * 1024), b''):
                src_hash.update(block)
                writer.write(block)
        shutil.copystat(src, dst)
        after = src.stat()
        if (after.st_size, after.st_mtime_ns) != expected:
            raise RuntimeError('Source changed while copying')
        value = src_hash.hexdigest()
        if dst.stat().st_size != expected[0] or digest(dst) != value:
            raise RuntimeError('Destination hash/size mismatch')
        return relative, expected[0], value, 'copied_and_verified', ''
    except (OSError, RuntimeError, ValueError) as exc:
        return relative, expected[0], '', 'failed', str(exc)


def copy_command(args):
    source = args.source.resolve(strict=True)
    location = args.destination.resolve(strict=True)
    if not source.is_dir() or not location.is_dir():
        raise ValueError('Source and destination must be existing directories')
    archive = location / ARCHIVE_NAME
    if inside(archive.resolve(), source) or inside(source, archive.resolve()):
        raise ValueError('Source and backup must be separate directories')
    entries = scan(source)
    total = sum(size for size, _ in entries.values())
    required = total
    marker_path = archive / '_transfer_control' / 'archive.json'
    if archive.exists():
        if not args.resume:
            raise ValueError('Backup folder exists; use --resume only for this tool\'s own backup')
        if not marker_path.is_file():
            raise ValueError('Existing folder has no matching backup marker')
        marker = json.loads(marker_path.read_text(encoding='utf-8'))
        if marker.get('kind') != MARKER_KIND or marker.get('source') != str(source):
            raise ValueError('Existing backup belongs to another source or tool')
        payload = archive / 'robust_uav_rl'
        required = sum(max(0, size - ((payload / rel).stat().st_size
                                     if (payload / rel).is_file() else 0))
                       for rel, (size, _) in entries.items())
    free = shutil.disk_usage(location).free
    print(f'Files: {len(entries):,}; source: {total/1e9:.3f} GB; destination free: {free/1e9:.3f} GB', flush=True)
    if free < required + MARGIN_BYTES:
        raise ValueError('Not enough free space; choose another drive/share. No files were deleted.')
    if args.dry_run:
        print('Dry run only. Planned archive: ' + str(archive))
        return 0
    control = archive / '_transfer_control'
    payload = archive / 'robust_uav_rl'
    control.mkdir(parents=True, exist_ok=True)
    payload.mkdir(parents=True, exist_ok=True)
    marker = {'kind': MARKER_KIND, 'source': str(source), 'audit_date': '2026-10-22',
              'status': 'copying', 'files': len(entries), 'bytes': total}
    marker_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding='utf-8')
    failures = []
    completed_bytes = 0
    next_progress = time.monotonic() + 10
    manifest = control / 'sha256_manifest.csv'
    with manifest.open('w', encoding='utf-8-sig', newline='') as out:
        writer = csv.writer(out)
        writer.writerow(['path','bytes','sha256','status','error'])
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = [pool.submit(copy_file, source, payload, rel, expected, args.resume)
                       for rel, expected in entries.items()]
            for i, future in enumerate(as_completed(futures), 1):
                row = future.result()
                writer.writerow(row)
                if row[3] == 'failed':
                    failures.append({'path': row[0], 'error': row[4]})
                completed_bytes += row[1]
                if time.monotonic() >= next_progress or i == len(entries):
                    out.flush()
                    print(f'{i:,}/{len(entries):,} files; {completed_bytes/1e9:.3f}/{total/1e9:.3f} GB; failures {len(failures)}', flush=True)
                    next_progress = time.monotonic() + 10
    end_entries = scan(source)
    changed = [rel for rel in entries.keys() | end_entries.keys()
               if entries.get(rel) != end_entries.get(rel)]
    payload_entries = scan(payload)
    extra = sorted(payload_entries.keys() - entries.keys())
    marker.update(status='verified' if not failures and not changed and not extra else 'needs_review',
                  failures=failures, source_changed_paths=sorted(changed),
                  unexpected_destination_paths=extra)
    marker_path.write_text(json.dumps(marker, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Archive: ' + str(archive))
    print('Status: ' + marker['status'])
    return 0 if marker['status'] == 'verified' else 2


def verify_file(payload, row):
    try:
        path = payload_path(payload, row['path'])
        if row['status'] not in {'copied_and_verified','verified_existing'}:
            return row['path'], 'Not verified during original copy'
        if not path.is_file() or path.stat().st_size != int(row['bytes']):
            return row['path'], 'Missing file or different size'
        if digest(path) != row['sha256']:
            return row['path'], 'SHA-256 mismatch'
        return None
    except (OSError, ValueError) as exc:
        return row['path'], str(exc)


def verify_command(args):
    archive = args.archive.resolve(strict=True)
    control = archive / '_transfer_control'
    marker = json.loads((control / 'archive.json').read_text(encoding='utf-8'))
    if marker.get('kind') != MARKER_KIND:
        raise ValueError('Not a recognized research backup')
    with (control / 'sha256_manifest.csv').open(encoding='utf-8-sig',newline='') as fh:
        rows = list(csv.DictReader(fh))
    payload = archive / 'robust_uav_rl'
    failures = []
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        for result in pool.map(lambda row: verify_file(payload, row), rows):
            if result:
                failures.append(result)
    expected = {row['path'] for row in rows}
    extra = sorted(scan(payload).keys() - expected)
    passed = (marker.get('status') == 'verified' and not failures and not extra
              and len(rows) == marker['files'] and len(expected) == len(rows))
    report = {'status':'verified' if passed else 'needs_review','files':len(rows),
              'failures':failures,'unexpected_paths':extra,
              'original_copy_status':marker.get('status')}
    (control / 'destination_verification.json').write_text(
        json.dumps(report,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps(report,ensure_ascii=False,indent=2))
    return 0 if passed else 2


def main():
    for stream in [sys.stdout, sys.stderr]:
        if hasattr(stream, 'reconfigure'):
            stream.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest='command', required=True)
    copy = sub.add_parser('copy', help='Copy the complete project, then verify SHA-256')
    copy.add_argument('--source', type=Path, default=Path(__file__).resolve().parents[2])
    copy.add_argument('--destination', type=Path, required=True, help='Existing external drive/share directory')
    copy.add_argument('--workers', type=int, choices=range(1,17), default=4)
    copy.add_argument('--resume', action='store_true')
    copy.add_argument('--dry-run', action='store_true')
    copy.set_defaults(run=copy_command)
    verify = sub.add_parser('verify', help='Verify the archive on the laptop without the source desktop')
    verify.add_argument('--archive', type=Path, required=True)
    verify.add_argument('--workers', type=int, choices=range(1,17), default=4)
    verify.set_defaults(run=verify_command)
    args = parser.parse_args()
    try:
        return args.run(args)
    except (OSError, ValueError, RuntimeError, KeyError, csv.Error) as exc:
        print('ERROR: ' + str(exc),file=sys.stderr)
        return 2


if __name__ == '__main__':
    raise SystemExit(main())
