"""Narrow GitHub API helper. Credentials stay in memory and are never logged.

Uses this PC's existing Git Credential Manager login. No additional packages.
"""
import http.client
import hashlib
import json
import os
import ssl
import socket
import subprocess
import sys
import time
from urllib.parse import quote, urlsplit
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
OWNER = 'smith44189'
REPOSITORY = 'robust_uav_rl'


class GitHubError(RuntimeError):
    def __init__(self, status, message):
        self.status = status
        super().__init__(f'GitHub HTTP {status}: {message}')


def github_token():
    env = dict(os.environ, GIT_TERMINAL_PROMPT='0', GCM_INTERACTIVE='never')
    result = subprocess.run(
        ['git', '-c', 'safe.directory='+str(ROOT), '-C', str(ROOT), 'credential', 'fill'],
        input='protocol=https\nhost=github.com\nusername='+OWNER+'\n\n',
        text=True, capture_output=True, encoding='utf-8', env=env)
    if result.returncode:
        raise RuntimeError('Existing GitHub credential could not be obtained non-interactively.')
    credential = dict(line.split('=',1) for line in result.stdout.splitlines() if '=' in line)
    token = credential.get('password')
    if not token:
        raise RuntimeError('Git Credential Manager returned no GitHub credential.')
    return token


def headers(token):
    return {'Authorization':'Bearer '+token,
            'Accept':'application/vnd.github+json',
            'X-GitHub-Api-Version':'2022-11-28',
            'User-Agent':'robust-uav-rl-private-research-migration'}


def request(method, path, data=None, token=None):
    if not path.startswith('/') or '\r' in path or '\n' in path:
        raise ValueError('Invalid API path')
    token = token or github_token()
    body = json.dumps(data).encode('utf-8') if data is not None else None
    request_headers = headers(token)
    if body is not None:
        request_headers['Content-Type']='application/json'
    conn = http.client.HTTPSConnection('api.github.com', timeout=120,
                                       context=ssl.create_default_context())
    try:
        conn.request(method, path, body=body, headers=request_headers)
        response = conn.getresponse()
        raw = response.read()
        obj = json.loads(raw.decode('utf-8')) if raw else {}
        if not 200 <= response.status < 300:
            message = obj.get('message','request failed') if isinstance(obj,dict) else 'request failed'
            raise GitHubError(response.status, message)
        return obj
    finally:
        conn.close()


def inspect_repository():
    token = github_token()
    account = request('GET','/user',token=token)
    if account.get('login','').lower()!=OWNER.lower():
        raise RuntimeError('Authenticated GitHub account is not the repository owner expected for this task.')
    repo = request('GET',f'/repos/{OWNER}/{REPOSITORY}',token=token)
    result = {'authenticated_login':account['login'],
              'repository':repo['full_name'],'private':repo['private'],
              'visibility':repo.get('visibility'),'default_branch':repo['default_branch'],
              'permissions':repo.get('permissions'), 'html_url':repo['html_url'],
              'size_kib':repo['size']}
    (Path(__file__).resolve().parent/'remote_inspection.json').write_text(
        json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    return result


class ProgressReader:
    def __init__(self,path,stream=None,size=None):
        self.path=Path(path)
        self.file=stream if stream is not None else self.path.open('rb')
        self.owns_file=stream is None
        self.total=size if size is not None else self.path.stat().st_size
        self.file.seek(0)
        self.sent=0
        self.started=time.monotonic()
        self.last=self.started

    def read(self,size=-1):
        block=self.file.read(max(size,256*1024) if size>0 else size)
        self.sent+=len(block)
        now=time.monotonic()
        if now-self.last>=10:
            elapsed=max(0.001,now-self.started)
            print(f'UPLOAD {self.path.name}: {100*self.sent/max(1,self.total):.1f}% ({self.sent/elapsed/1e6:.2f} MB/s)',flush=True)
            self.last=now
        return block

    def close(self):
        if self.owns_file:
            self.file.close()


def upload_asset(repository,release_id,path,token,stream=None,size=None):
    path=Path(path)
    if not path.name.isascii():
        raise ValueError('Use ASCII asset filenames')
    request_headers=headers(token)
    request_headers.update({'Content-Type':'application/octet-stream',
                            'Content-Length':str(size if size is not None else path.stat().st_size)})
    conn=http.client.HTTPSConnection('uploads.github.com',timeout=180,
                                     context=ssl.create_default_context(),blocksize=1024*1024)
    reader=ProgressReader(path,stream=stream,size=size)
    try:
        conn.connect()
        conn.sock.setsockopt(socket.SOL_SOCKET,socket.SO_SNDBUF,4*1024*1024)
        conn.request('POST',f'/repos/{repository}/releases/{release_id}/assets?name='+quote(path.name),
                     body=reader,headers=request_headers)
        response=conn.getresponse()
        raw=response.read()
        obj=json.loads(raw.decode('utf-8')) if raw else {}
        if not 200<=response.status<300:
            raise GitHubError(response.status,obj.get('message','Asset upload failed'))
        return obj
    finally:
        reader.close()
        conn.close()


def download_asset(repository,asset,output,token,expected_hash=None):
    """Never forward the API credential to the signed download redirect."""
    output=Path(output)
    if output.exists():
        raise FileExistsError(output)
    host='api.github.com'
    path=f'/repos/{repository}/releases/assets/{asset["id"]}'
    request_headers=headers(token)
    request_headers['Accept']='application/octet-stream'
    conn=http.client.HTTPSConnection(host,timeout=180,context=ssl.create_default_context())
    try:
        conn.request('GET',path,headers=request_headers)
        response=conn.getresponse()
        if response.status==302:
            location=response.getheader('Location')
            response.read()
            conn.close()
            url=urlsplit(location)
            if url.scheme!='https' or not url.hostname or not (
                url.hostname.endswith('.githubusercontent.com') or url.hostname=='github.com'):
                raise RuntimeError('Unexpected asset download host')
            conn=http.client.HTTPSConnection(url.hostname,timeout=180,context=ssl.create_default_context())
            target=url.path+('?' +url.query if url.query else '')
            conn.request('GET',target,headers={'User-Agent':'robust-uav-rl-private-research-migration'})
            response=conn.getresponse()
        if response.status!=200:
            response.read()
            raise GitHubError(response.status,'Asset download failed')
        output.parent.mkdir(parents=True,exist_ok=True)
        value=hashlib.sha256()
        count=0
        last=time.monotonic()
        with output.open('xb') as fh:
            for block in iter(lambda:response.read(1024*1024),b''):
                value.update(block)
                fh.write(block)
                count+=len(block)
                if time.monotonic()-last>=10:
                    print(f'DOWNLOAD {asset["name"]}: {count/1e6:.0f} MB',flush=True)
                    last=time.monotonic()
        actual=value.hexdigest()
        remote=asset.get('digest','')
        if count!=asset['size'] or (expected_hash and actual!=expected_hash) or (
            remote.startswith('sha256:') and actual!=remote.split(':',1)[1]):
            raise RuntimeError('Downloaded asset hash or size mismatch')
        return actual
    finally:
        conn.close()


if __name__=='__main__':
    for stream in [sys.stdout,sys.stderr]:
        if hasattr(stream,'reconfigure'):
            stream.reconfigure(encoding='utf-8',errors='backslashreplace')
    try:
        print(json.dumps(inspect_repository(),ensure_ascii=False,indent=2))
    except Exception as exc:
        print(type(exc).__name__+': '+str(exc),file=sys.stderr)
        raise SystemExit(2)
