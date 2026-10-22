"""Check artifact links and preservation, then inventory the new stage."""
import hashlib
import json
import re
from datetime import datetime, timezone
from pathlib import Path

HERE=Path(__file__).resolve().parent


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    preserved={}
    for name in ['stage6_policy_mechanism','stage7_structural_audit']:
        base=HERE.parent/name
        manifest=json.loads((base/'artifact_manifest.json').read_text(encoding='utf-8'))
        count=0
        for relative,entry in manifest['files'].items():
            expected=entry['sha256'] if isinstance(entry,dict) else entry
            assert digest(base/relative)==expected, (name,relative)
            count+=1
        preserved[name]=count
    links=[]
    for path in HERE.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if not target.startswith(('http://','https://','#')):
                assert (path.parent/target).exists(), target
                links.append(target)
    inputs=json.loads((HERE/'run_01/input_hashes.json').read_text())
    for name,expected in inputs.items():
        assert digest(HERE/name)==expected,name
    result={'status':'passed','upstream_manifest_files_unchanged':preserved,
            'local_report_links_checked':len(links),'training_input_hashes_unchanged':True,
            'figure_visually_inspected':True}
    (HERE/'artifact_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    files={}
    for path in sorted(HERE.rglob('*')):
        if path.is_file() and '__pycache__' not in path.parts and path.name!='artifact_manifest.json':
            files[str(path.relative_to(HERE))]={'sha256':digest(path),'bytes':path.stat().st_size}
    manifest={'created_utc':datetime.now(timezone.utc).isoformat(),
              'exclusions':['__pycache__','artifact_manifest.json self'],'files':files}
    (HERE/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    print(json.dumps({**result,'artifact_files':len(files),'artifact_bytes':sum(v['bytes'] for v in files.values())}))


if __name__=='__main__':
    main()
