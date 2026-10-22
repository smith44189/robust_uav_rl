"""Restore private Release data after cloning. Uses standard Python only."""
import argparse
import json
import shutil
import sys
from pathlib import Path
from urllib.parse import quote

from archive_tools import extract_checked, file_hash
from github_archive_api import github_token, request, download_asset

ROOT=Path(__file__).resolve().parents[2]
REPOSITORY='smith44189/robust_uav_rl'
TAG='research-archive-2026-10-22'


def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--destination',type=Path,default=ROOT)
    parser.add_argument('--tag',default=TAG)
    parser.add_argument('--part',action='append',help='Optional selected ZIP name; default restores all data ZIPs')
    parser.add_argument('--download-directory',type=Path)
    args=parser.parse_args()
    destination=args.destination.resolve()
    if not destination.is_dir():
        raise ValueError('Destination must be an existing directory')
    download=args.download_directory.resolve() if args.download_directory else destination/'.restore_downloads'
    download.mkdir(parents=True,exist_ok=True)
    token=github_token()
    repo=request('GET',f'/repos/{REPOSITORY}',token=token)
    if not repo['private']:
        raise RuntimeError('Expected the private research archive repository')
    release=request('GET',f'/repos/{REPOSITORY}/releases/tags/'+quote(args.tag,safe=''),token=token)
    if release['draft']:
        raise RuntimeError('Archive release is not complete/published yet')
    assets={}
    page=1
    while True:
        batch=request('GET',f'/repos/{REPOSITORY}/releases/{release["id"]}/assets?per_page=100&page={page}',token=token)
        assets.update({a['name']:a for a in batch})
        if len(batch)<100:
            break
        page+=1
    asset=assets.get('archive_manifest.json')
    if not asset:
        raise RuntimeError('Archive manifest not present')
    manifest_path=download/'archive_manifest.json'
    if manifest_path.exists():
        if asset.get('digest')!='sha256:'+file_hash(manifest_path):
            raise RuntimeError('Existing downloaded manifest differs; use a fresh download directory')
    else:
        download_asset(REPOSITORY,asset,manifest_path,token)
    manifest=json.loads(manifest_path.read_text(encoding='utf-8'))
    if manifest.get('status')!='complete':
        raise RuntimeError('Archive manifest does not indicate a complete upload')
    parts=[part for part in manifest['parts'] if not args.part or part['name'] in args.part]
    if args.part and {p['name'] for p in parts}!=set(args.part):
        raise ValueError('Requested part name was not found in the manifest')
    count=0
    for part in parts:
        asset=assets.get(part['name'])
        if not asset or asset['size']!=part['bytes'] or asset.get('digest')!='sha256:'+part['sha256']:
            raise RuntimeError('Release asset differs from the manifest: '+part['name'])
        existing_bytes=sum(r['bytes'] for r in part['files'] if not (destination/r['path']).exists())
        needed=part['bytes']+existing_bytes+256*1024**2
        if shutil.disk_usage(download).free<needed:
            raise RuntimeError('Insufficient space for this download and extraction')
        local=download/part['name']
        if local.exists():
            if file_hash(local)!=part['sha256']:
                raise RuntimeError('Existing ZIP differs; use a fresh download directory')
        else:
            download_asset(REPOSITORY,asset,local,token,part['sha256'])
        count+=extract_checked(local,destination,part['files'])
        if not local.resolve().is_relative_to(download.resolve()):
            raise RuntimeError('Temporary ZIP is outside download directory')
        local.unlink()  # Only this tool's verified downloaded ZIP; research files are never deleted.
        print('RESTORED '+part['name'],flush=True)
    print(json.dumps({'status':'restored_and_verified','files':count,'parts':len(parts)},indent=2))


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        raise SystemExit(2)
