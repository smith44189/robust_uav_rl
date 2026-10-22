"""Publish checked ZIP parts to the authorized private research Release.

Publication plan is made locally first. Original research files are never removed.
Only generated, hash-verified staging ZIPs are deleted after server verification.
"""
import argparse
import json
import os
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from urllib.parse import quote

from archive_tools import file_hash, pack
from github_archive_api import GitHubError, github_token, request, upload_asset
from history_bundle import publish_history

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent
REPOSITORY='smith44189/robust_uav_rl'
TAG='research-archive-2026-10-22'
BRANCH='research-backup-2026-10-22'


def write_json(path,obj):
    temp=path.with_name(path.name+'.writing')
    temp.write_text(json.dumps(obj,ensure_ascii=False,indent=2),encoding='utf-8')
    os.replace(temp,path)


def git(*args):
    return subprocess.run(['git','-c','safe.directory='+str(ROOT),'-C',str(ROOT),*args],
                          capture_output=True,check=True).stdout.decode('utf-8').strip()


def release_assets(release_id,token):
    result=[]
    page=1
    while True:
        rows=request('GET',f'/repos/{REPOSITORY}/releases/{release_id}/assets?per_page=100&page={page}',token=token)
        result.extend(rows)
        if len(rows)<100:
            return {a['name']:a for a in result}
        page+=1


def verified_server_asset(asset,record):
    if (asset.get('state')!='uploaded' or asset['size']!=record['bytes']
        or asset.get('digest')!='sha256:'+record['sha256']):
        raise RuntimeError('Server size/digest differs: '+record['name'])
    return {'id':asset['id'],'name':asset['name'],'bytes':asset['size'],
            'sha256':record['sha256'],'server_digest':asset['digest'],
            'download_url':asset['browser_download_url']}


def main():
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=range(1,9),default=3)
    parser.add_argument('--memory',action='store_true',help='Keep at most workers ZIPs in RAM instead of filling the staging drive')
    args=parser.parse_args()
    plan=json.loads((HERE/'publication_plan.json').read_text(encoding='utf-8'))
    if plan['repo']!=REPOSITORY or plan['release_tag']!=TAG or Path(plan['root']).resolve()!=ROOT:
        raise RuntimeError('Unexpected publication plan')
    stage=Path(plan['stage']).resolve()
    if stage.is_relative_to(ROOT) or not stage.is_dir():
        raise RuntimeError('Staging must be an existing directory outside the research tree')
    token=github_token()
    repo=request('GET',f'/repos/{REPOSITORY}',token=token)
    if not repo['private'] or not repo.get('permissions',{}).get('push'):
        raise RuntimeError('Repository is not private or lacks push access')
    commit=git('rev-parse','HEAD')
    if git('branch','--show-current')!=BRANCH:
        raise RuntimeError('Use the separate archive branch, never the default main branch')
    remote=request('GET',f'/repos/{REPOSITORY}/git/ref/heads/{BRANCH}',token=token)
    if remote['object']['sha']!=commit:
        raise RuntimeError('Push and verify the prepared archive branch commit before uploading assets')
    state_file=stage/'upload_state.json'
    previous=json.loads(state_file.read_text(encoding='utf-8')) if state_file.exists() else None
    if previous:
        if previous['repo']!=REPOSITORY or previous['tag']!=TAG or previous['commit']!=commit:
            raise RuntimeError('Resume state belongs to another repository/tag/commit')
        release=request('GET',f'/repos/{REPOSITORY}/releases/{previous["release_id"]}',token=token)
    else:
        matches=[r for r in request('GET',f'/repos/{REPOSITORY}/releases?per_page=100',token=token)
                 if r['tag_name']==TAG]
        if len(matches)>1:
            raise RuntimeError('More than one release uses the requested tag')
        release=matches[0] if matches else None
    if release is None:
        release=request('POST',f'/repos/{REPOSITORY}/releases',{
            'tag_name':TAG,'target_commitish':commit,
            'name':'Research archive — 2026-10-22',
            'body':'Upload in progress. ZIP parts and SHA-256 manifest are being verified.',
            'draft':True,'prerelease':False},token=token)
    if not release['draft']:
        raise RuntimeError('Release is already published; do not modify the frozen archive')
    release_id=release['id']
    existing=release_assets(release_id,token)
    state=previous if previous else {
        'date':'2026-10-22','repo':REPOSITORY,'tag':TAG,'branch':BRANCH,'commit':commit,
        'release_id':release_id,'status':'uploading','parts':{}}
    if state['release_id']!=release_id or state['commit']!=commit:
        raise RuntimeError('Resume state belongs to another release/commit')
    lock=threading.Lock()
    write_json(state_file,state)
    started=time.monotonic()

    def upload_part(spec):
        name=spec['name']
        local=stage/name
        record_file=stage/(name+'.record.json')
        record=json.loads(record_file.read_text(encoding='utf-8')) if record_file.exists() else None
        memory_buffer=None
        if record and name in existing:
            server=verified_server_asset(existing[name],record)
            with lock:
                state['parts'][name]=server
                write_json(state_file,state)
            return record,server
        if args.memory:
            print('START '+name+' (RAM staging)',flush=True)
            generated,memory_buffer=pack(ROOT,local,spec['files'],memory=True)
            if record and generated['sha256']!=record['sha256']:
                memory_buffer.close()
                raise RuntimeError('Resume ZIP bytes differ: '+name)
            record=generated
            write_json(record_file,record)
        elif record:
            if not local.is_file() or file_hash(local)!=record['sha256']:
                raise RuntimeError('Local resume ZIP is missing/different: '+name)
        else:
            print('START '+name,flush=True)
            record=pack(ROOT,local,spec['files'])
            if record['bytes']>=2_000_000_000:
                raise RuntimeError('ZIP exceeds conservative Release asset size target')
            write_json(record_file,record)
        if name in existing:
            server=verified_server_asset(existing[name],record)
        else:
            asset=None
            for attempt in range(1,4):
                try:
                    asset=upload_asset(REPOSITORY,release_id,local,token,
                                       stream=memory_buffer,size=record['bytes'])
                    break
                except (OSError,GitHubError) as exc:
                    found=release_assets(release_id,token).get(name)
                    if found and found.get('state')=='uploaded':
                        asset=found
                        break
                    if found:
                        if (name not in existing and found.get('state')=='starter'
                            and found.get('digest') is None and found['size']==record['bytes']):
                            fresh_release=request('GET',f'/repos/{REPOSITORY}/releases/{release_id}',token=token)
                            if not fresh_release['draft']:
                                raise RuntimeError('Do not remove temporary assets after publication') from exc
                            request('DELETE',f'/repos/{REPOSITORY}/releases/assets/{found["id"]}',token=token)
                        else:
                            raise RuntimeError('Incomplete remote asset needs review: '+name) from exc
                    if attempt==3:
                        raise
                    print(f'RETRY {name}, attempt {attempt+1}',flush=True)
                    time.sleep(min(5*attempt,10))
            server=verified_server_asset(asset,record)
        with lock:
            state['parts'][name]=server
            write_json(state_file,state)
            done=len(state['parts'])
        if memory_buffer is not None:
            memory_buffer.close()
        else:
            if local.resolve().parent!=stage or local.name!=spec['name']:
                raise RuntimeError('Staging cleanup path is not the generated ZIP')
            local.unlink()
        print(f'VERIFIED {name} ({done}/{len(plan["parts"])})',flush=True)
        return record,server

    records={}
    servers={}
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        priority={'support':0,'data':1,'models':2}
        ordered=sorted(plan['parts'],key=lambda spec:(priority[spec['kind']],spec['name']))
        futures=[pool.submit(upload_part,spec) for spec in ordered]
        for future in as_completed(futures):
            record,server=future.result()
            records[record['name']]=record
            servers[server['name']]=server
    if set(records)!={spec['name'] for spec in plan['parts']}:
        raise RuntimeError('Missing ZIP parts')
    all_paths=[r['path'] for part in records.values() for r in part['files']]
    planned=[r['path'] for part in plan['parts'] for r in part['files']]
    if len(all_paths)!=len(set(all_paths)) or set(all_paths)!=set(planned):
        raise RuntimeError('Archive member coverage mismatch')

    # User branches/tags are also retained as a portable Git bundle. Codex internal
    # recovery refs and credential-containing external repository histories are excluded.
    bundle_record=publish_history(REPOSITORY,release_id,stage,ROOT,token)

    manifest={'format':'robust-uav-rl-archive-v1','status':'complete','date':'2026-10-22',
              'repository':REPOSITORY,'branch':BRANCH,'base_commit':commit,'release_tag':TAG,
              'parts':[records[name] for name in sorted(records)],
              'source_file_count':len(all_paths),
              'source_bytes':sum(part['source_bytes'] for part in records.values()),
              'excluded_local_settings':plan['excluded_local_settings'],
              'git_history_bundle':bundle_record,
              'note':'Cached files, root Git internals and external credential-bearing launch settings are excluded; frozen research files retain original contents.'}
    manifest_path=stage/'archive_manifest.json'
    write_json(manifest_path,manifest)
    manifest_record={'name':manifest_path.name,'bytes':manifest_path.stat().st_size,
                     'sha256':file_hash(manifest_path)}
    assets=release_assets(release_id,token)
    manifest_asset=assets.get(manifest_path.name) or upload_asset(REPOSITORY,release_id,manifest_path,token)
    manifest_server=verified_server_asset(manifest_asset,manifest_record)

    assets=release_assets(release_id,token)
    expected=set(records)|{p['name'] for p in bundle_record['parts']}|{manifest_path.name}
    if set(assets)!=expected:
        raise RuntimeError('Remote release has missing/unexpected assets')
    for name,record in records.items():
        verified_server_asset(assets[name],record)
    for part in bundle_record['parts']:
        verified_server_asset(assets[part['name']],part)
    verified_server_asset(assets[manifest_path.name],manifest_record)
    body=('Private research archive of the source snapshot '+commit+'.\n\n'
          f'- {len(records)} independent ZIP parts: all {len(all_paths):,} archived research files.\n'
          '- All 5,906 model checkpoints are retained; failed/superseded runs remain historical evidence.\n'
          '- ZIP member SHA-256 values were checked locally; server asset SHA-256 and sizes match.\n'
          '- archive_manifest.json records original relative paths and file hashes.\n'
          '- git-history.bundle.partNNN files reassemble the verified user Git history bundle.\n'
          '- Clone the repository, then follow RESTORE.md to restore data.\n'
          '- Cache files and credential-bearing external launch settings are excluded.\n')
    result=request('PATCH',f'/repos/{REPOSITORY}/releases/{release_id}',
                   {'draft':False,'body':body,'make_latest':'false'},token=token)
    state.update(status='complete',release_url=result['html_url'],
                 archive_files=len(all_paths),source_bytes=manifest['source_bytes'],
                 uploaded_bytes=sum(a['size'] for a in assets.values()),
                 elapsed_seconds=round(time.monotonic()-started,1))
    write_json(state_file,state)
    summary={'date':'2026-10-22','status':'complete','repository':REPOSITORY,
             'private':True,'branch':BRANCH,'base_commit':commit,'release_url':result['html_url'],
             'release_id':release_id,'zip_parts':len(records),'archive_files':len(all_paths),
             'source_bytes':manifest['source_bytes'],'uploaded_bytes':state['uploaded_bytes'],
             'manifest_asset':manifest_server,'git_history_bundle':bundle_record,
             'assets':[servers[name] for name in sorted(servers)],
             'local_zip_member_hashes_verified':True,'all_server_digests_verified':True,
             'research_source_files_removed':0,'elapsed_seconds':state['elapsed_seconds']}
    write_json(HERE/'release_assets.json',summary)
    print(json.dumps({k:v for k,v in summary.items() if k not in {'assets','manifest_asset','git_history_bundle'}},
                     ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':
    try:
        main()
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        raise SystemExit(2)
