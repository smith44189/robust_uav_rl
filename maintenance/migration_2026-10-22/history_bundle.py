"""Publish a verified Git history bundle as small, independently hashed parts."""
import hashlib
import json
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from archive_tools import file_hash
from github_archive_api import request,upload_asset


def assets_for(repository,release_id,token):
    result={}
    page=1
    while True:
        rows=request('GET',f'/repos/{repository}/releases/{release_id}/assets?per_page=100&page={page}',token=token)
        result.update({a['name']:a for a in rows})
        if len(rows)<100:
            return result
        page+=1


def publish_history(repository,release_id,stage,root,token):
    stage=Path(stage).resolve()
    root=Path(root).resolve()
    bundle=stage/'git-history.bundle'
    command=['git','-c','safe.directory='+str(root),'-c','gc.auto=0','-c','pack.threads=2',
             '-c','pack.windowMemory=32m','-c','pack.deltaCacheSize=32m','-C',str(root)]
    if not bundle.exists():
        subprocess.run(command+['bundle','create',str(bundle),'--branches','--tags'],capture_output=True,check=True)
    subprocess.run(command+['bundle','verify',str(bundle)],capture_output=True,check=True)
    records=[]
    with bundle.open('rb') as reader:
        index=1
        for block in iter(lambda:reader.read(96*1024**2),b''):
            name=f'git-history.bundle.part{index:03d}'
            path=stage/name
            sha=hashlib.sha256(block).hexdigest()
            if path.exists():
                assert path.stat().st_size==len(block) and file_hash(path)==sha
            else:
                with path.open('xb') as out:
                    out.write(block)
            records.append({'name':name,'bytes':len(block),'sha256':sha,'index':index})
            index+=1
    existing=assets_for(repository,release_id,token)

    def send(record):
        name=record['name']
        asset=existing.get(name)
        for attempt in range(3):
            if asset and asset['state']=='uploaded':
                break
            if asset:
                raise RuntimeError('Pre-existing incomplete history part requires review: '+name)
            try:
                asset=upload_asset(repository,release_id,stage/name,token)
            except OSError:
                found=assets_for(repository,release_id,token).get(name)
                if found and found['state']=='uploaded':
                    asset=found
                    break
                if found:
                    release=request('GET',f'/repos/{repository}/releases/{release_id}',token=token)
                    assert release['draft'] and found['state']=='starter' and found.get('digest') is None
                    assert name not in existing and found['size']==record['bytes']
                    request('DELETE',f'/repos/{repository}/releases/assets/{found["id"]}',token=token)
                if attempt==2:
                    raise
                time.sleep(3)
        assert asset and asset['state']=='uploaded' and asset['size']==record['bytes']
        assert asset['digest']=='sha256:'+record['sha256']
        print('HISTORY_PART_VERIFIED '+name,flush=True)
        return dict(record,id=asset['id'],server_digest=asset['digest'],
                    download_url=asset['browser_download_url'])
    with ThreadPoolExecutor(max_workers=2) as pool:
        verified=list(pool.map(send,records))
    result={'name':bundle.name,'bytes':bundle.stat().st_size,'sha256':file_hash(bundle),
            'split':True,'parts':verified,'git_bundle_verified':True}
    (stage/'history_bundle_record.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    return result
