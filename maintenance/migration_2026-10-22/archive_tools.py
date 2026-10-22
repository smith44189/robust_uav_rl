"""Byte-preserving ZIP creation and checked extraction for research archives."""
import hashlib
import io
import json
import os
import shutil
import time
import zipfile
from pathlib import Path, PurePosixPath


def file_hash(path):
    value=hashlib.sha256()
    with Path(path).open('rb') as fh:
        for block in iter(lambda:fh.read(1024*1024),b''):
            value.update(block)
    return value.hexdigest()


def safe_path(root,relative):
    parts=PurePosixPath(relative)
    if parts.is_absolute() or '..' in parts.parts or '\\' in relative or ':' in relative:
        raise ValueError('Unsafe archive path: '+relative)
    root=Path(root).resolve()
    if os.name=='nt':
        text=str(root)
        if not text.startswith('\\\\?\\'):
            text=('\\\\?\\UNC\\'+text[2:]) if text.startswith('\\\\') else ('\\\\?\\'+text)
            root=Path(text)
    result=root.joinpath(*parts.parts)
    if not result.resolve().is_relative_to(root.resolve()):
        raise ValueError('Archive path leaves destination: '+relative)
    return result


def pack(root,output,entries,progress=True,memory=False):
    """Hash while reading the source, then independently check every ZIP member."""
    root=Path(root)
    output=Path(output)
    if not memory and output.exists():
        raise FileExistsError(output)
    if not memory:
        output.parent.mkdir(parents=True,exist_ok=True)
    stream=io.BytesIO() if memory else output
    file_records=[]
    completed=0
    last_progress=time.monotonic()
    with zipfile.ZipFile(stream,'w' if memory else 'x',compression=zipfile.ZIP_DEFLATED,
                         compresslevel=1,allowZip64=True,strict_timestamps=False) as zf:
        for entry in entries:
            src=safe_path(root,entry['path'])
            before=src.stat()
            if before.st_size!=entry['bytes'] or before.st_mtime_ns!=entry['mtime_ns']:
                raise RuntimeError('Source changed before packaging: '+entry['path'])
            value=hashlib.sha256()
            info=zipfile.ZipInfo.from_file(src,arcname=entry['path'],strict_timestamps=False)
            info.compress_type=zipfile.ZIP_DEFLATED
            info._compresslevel=1
            with src.open('rb') as reader,zf.open(info,'w',force_zip64=True) as writer:
                for block in iter(lambda:reader.read(1024*1024),b''):
                    value.update(block)
                    writer.write(block)
            after=src.stat()
            if (after.st_size,after.st_mtime_ns)!=(before.st_size,before.st_mtime_ns):
                raise RuntimeError('Source changed while packaging: '+entry['path'])
            file_records.append({'path':entry['path'],'bytes':before.st_size,
                                 'sha256':value.hexdigest()})
            completed+=before.st_size
            if progress and time.monotonic()-last_progress>=10:
                print(f'PACK {output.name}: {completed/1e6:.0f} MB source read',flush=True)
                last_progress=time.monotonic()
    with zipfile.ZipFile(stream) as zf:
        names=zf.namelist()
        if len(names)!=len(set(names)) or set(names)!={r['path'] for r in file_records}:
            raise RuntimeError('Unexpected ZIP member list')
        for record in file_records:
            value=hashlib.sha256()
            with zf.open(record['path']) as fh:
                for block in iter(lambda:fh.read(1024*1024),b''):
                    value.update(block)
            if value.hexdigest()!=record['sha256']:
                raise RuntimeError('Pack verification failed: '+record['path'])
    record={'name':output.name,'bytes':len(stream.getbuffer()) if memory else output.stat().st_size,
            'sha256':hashlib.sha256(stream.getbuffer()).hexdigest() if memory else file_hash(output),
            'source_bytes':completed,'files':file_records,'local_zip_contents_verified':True}
    if memory:
        stream.seek(0)
        return record,stream
    return record


def extract_checked(archive,destination,records):
    destination=Path(destination)
    with zipfile.ZipFile(archive) as zf:
        actual=zf.namelist()
        expected={r['path']:r for r in records}
        if len(actual)!=len(set(actual)) or set(actual)!=set(expected):
            raise RuntimeError('ZIP member list differs from the manifest')
        for name,record in expected.items():
            path=safe_path(destination,name)
            if path.exists():
                if not path.is_file() or path.stat().st_size!=record['bytes'] or file_hash(path)!=record['sha256']:
                    raise RuntimeError('Existing file differs; nothing will overwrite it: '+name)
                continue
            path.parent.mkdir(parents=True,exist_ok=True)
            value=hashlib.sha256()
            with zf.open(name) as reader,path.open('xb') as writer:
                for block in iter(lambda:reader.read(1024*1024),b''):
                    value.update(block)
                    writer.write(block)
            if path.stat().st_size!=record['bytes'] or value.hexdigest()!=record['sha256']:
                raise RuntimeError('Extracted file hash/size mismatch: '+name)
    return len(records)
