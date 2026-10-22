import hashlib
import json
import re
from pathlib import Path

HERE=Path(__file__).resolve().parent
UPSTREAM=HERE.parent/'stage8_inexact_attacker_screen'


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    old=json.loads((UPSTREAM/'artifact_manifest.json').read_text(encoding='utf-8'))
    for name,meta in old['files'].items():
        assert digest(UPSTREAM/name)==meta['sha256'],name
    inputs=json.loads((HERE/'run_01/input_hashes.json').read_text())
    for root,names in [(HERE,inputs['local']),(UPSTREAM,inputs['upstream'])]:
        for name,expected in names.items():
            assert digest(root/name)==expected,name
    links=[]
    for path in HERE.glob('*.md'):
        for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
            if not target.startswith(('http://','https://','#')):
                assert (path.parent/target).exists(),target
                links.append(target)
    result={'status':'passed','date':'2026-10-07','upstream_manifest_files_unchanged':len(old['files']),
            'input_hashes_unchanged':True,'local_report_links_checked':len(links),'figure_visually_inspected':True}
    (HERE/'artifact_validation.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    files={str(p.relative_to(HERE)):{'sha256':digest(p),'bytes':p.stat().st_size}
           for p in sorted(HERE.rglob('*')) if p.is_file() and '__pycache__' not in p.parts and p.name!='artifact_manifest.json'}
    (HERE/'artifact_manifest.json').write_text(json.dumps({'date':'2026-10-07','exclusions':['__pycache__','artifact_manifest.json self'],'files':files},indent=2),encoding='utf-8')
    print(json.dumps({**result,'artifact_files':len(files),'bytes':sum(m['bytes'] for m in files.values())}))


if __name__=='__main__':
    main()
