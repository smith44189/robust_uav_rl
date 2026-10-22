"""Check local evidence links and preserve hashes of the previous draft."""
import hashlib
import json
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parent
parent = ROOT.parent/'submission_draft_2026-10-15'
previous = json.loads((parent/'artifact_manifest.json').read_text(encoding='utf-8'))
parent_checks = {name:hashlib.sha256((parent/name).read_bytes()).hexdigest()==sha
                 for name,sha in previous['sha256'].items()}
assert all(parent_checks.values())
results = json.loads((ROOT/'validation_results.json').read_text(encoding='utf-8'))
assert results['status'] == 'passed'
links = []
for path in ROOT.glob('*.md'):
    for target in re.findall(r'\]\(([^)]+)\)',path.read_text(encoding='utf-8')):
        if target.startswith(('https://','http://','#')):
            continue
        name = target.split('#')[0]
        exists = (ROOT/name).exists() or name in ['artifact_manifest.json','final_integrity_check.json']
        links.append(dict(source=path.name,target=target,exists=exists))
assert all(link['exists'] for link in links), links
report = dict(status='passed',previous_draft_hashes_unchanged=parent_checks,
              local_links=links,validation_status=results['status'],
              figure_visual_review='passed: inspected rendered PNG after legend repositioning',
              scope='Local evidence integrity; not formal mathematical verification or literature-priority certification.')
(ROOT/'final_integrity_check.json').write_text(json.dumps(report,indent=2,ensure_ascii=False),encoding='utf-8')
hashes = {p.relative_to(ROOT).as_posix():hashlib.sha256(p.read_bytes()).hexdigest()
          for p in sorted(ROOT.rglob('*'))
          if p.is_file() and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts}
manifest = dict(stage='Decision criterion separation and exact-evaluation complexity',
                date='2026-10-15',sha256=hashes,
                parent_manifest_sha256=hashlib.sha256((parent/'artifact_manifest.json').read_bytes()).hexdigest())
(ROOT/'artifact_manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding='utf-8')
print(json.dumps(dict(status=report['status'],local_links=len(links),
                     previous_draft_files=len(parent_checks),stage_files=len(hashes))))
