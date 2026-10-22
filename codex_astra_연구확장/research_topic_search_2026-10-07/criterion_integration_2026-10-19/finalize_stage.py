"""Preserve older stages and validate the completed local research artifacts."""
from pathlib import Path
import hashlib,json,re

HERE=Path(__file__).resolve().parent
BASE=HERE.parent
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def save(name,data):(HERE/name).write_text(json.dumps(data,ensure_ascii=False,indent=2),encoding='utf-8')

old=json.loads((HERE/'source_snapshot_before.json').read_text(encoding='utf-8'))
violations=[]
for name,record in old['files'].items():
    p=BASE/name
    if not p.exists():violations.append({'file':name,'issue':'missing'});continue
    st=p.stat()
    now={'sha256':sha(p),'size':st.st_size,'mtime_ns':st.st_mtime_ns}
    if now!=record:violations.append({'file':name,'issue':'changed'})
for name,mt in old['directories'].items():
    if not (BASE/name).is_dir() or (BASE/name).stat().st_mtime_ns!=mt:
        violations.append({'directory':name,'issue':'changed mtime or missing'})
stages=sorted({name.split('/')[0] for name in old['files']})
now_files={p.relative_to(BASE).as_posix() for s in stages for p in (BASE/s).rglob('*') if p.is_file()}
new_old_files=sorted(now_files-set(old['files']))
if new_old_files:violations.append({'issue':'new files in frozen stages','files':new_old_files})
save('source_preservation.json',{'status':'passed' if not violations else 'failed','files_checked':len(old['files']),
     'directories_checked':len(old['directories']),'stages':stages,'violations':violations,'access_times_checked':False})

r=json.loads((HERE/'frontier_results.json').read_text())
p=json.loads((HERE/'pdf_validation.json').read_text())
m=(HERE/'manuscript.md').read_text(encoding='utf-8')
first=r['rows'][0]
k15=next(row for row in first['frontier'] if row['k']==1.5)
checks={
    'all_frozen_sources_preserved':not violations,
    'numeric_frontier_passed':r['status']=='passed' and r['checks']==3088,
    'final_run_full_occupancy_lp_count':r['full_occupancy_lp_solves']==84,
    'lp_formula_error_below_1e_minus_9':r['maximum_lp_error']<1e-9,
    'current_proof_matches_verified_hash':r['proof_sha256']==sha(HERE/'approximation_frontier.md'),
    'k_1_5_ratio':abs(k15['ratio']-12.15939998499925)<1e-11,
    'critical_factor':1<first['critical_k']<2,
    'no_new_environment_observations':r['new_environment_observations']==0,
    'pdf_eight_pages':p['pdf_pages']==8,
    'pdf_geometric_checks':p['status']=='passed' and not p['math_boxes_outside_frame'],
    'all_pdf_pages_visually_reviewed':p.get('visual_review_status')=='passed' and p.get('visual_reviewed_pages')==list(range(1,9)),
    'current_pdf_matches_validation':p['pdf_sha256']==sha(HERE/'output/pdf/common_reward_regret_draft.pdf'),
    'inline_math_not_silently_dropped':p['math_boxes']==p['inline_math_occurrences']+p['display_equations'],
    'main_text_has_eight_segments':len(m.split('<!-- pagebreak -->'))==8,
    'math_delimiters_balanced':m.count('$')%2==0,
    'approximate_result_not_attributed_to_independent_reviewer':'same-agent' in r['review_scope'],
    'relative_and_absolute_error_caveats_present':'fixed absolute' in m and 'interval width' in m,
    'old_calibration_not_G_evidence':'are not evidence of learning performance for $G$' in m,
}
# Write these before resolving links that point to the final generated artifacts.
save('final_integrity_check.json',{'status':'pending'})
save('artifact_manifest.json',{'status':'pending'})
broken=[]
for md in HERE.glob('*.md'):
    for link in re.findall(r'\[[^\]]*\]\(([^)]+)\)',md.read_text(encoding='utf-8')):
        if link.startswith(('https://','http://','#')):continue
        dest=(md.parent/link.split('#')[0]).resolve()
        if not dest.exists():broken.append({'document':md.name,'target':link})
checks['all_local_document_links_resolve']=not broken
result={'status':'passed' if all(checks.values()) else 'failed','date':'2026-10-19',
        'checks':checks,'checks_passed':sum(checks.values()),'checks_total':len(checks),
        'broken_links':broken,'frozen_files_checked':len(old['files']),
        'new_environment_observations':0,'final_successful_run_lp_solves':84,
        'lp_count_scope':'84 final successful-run solves; exploratory failed run excluded, total development calls not counted',
        'independent_new_review':False,'publication_priority_certified':False,
        'decision':'retain a focused theoretical note; no current justification to expand main-track investment',
        'original_five_workday_cap_restarted':False,
        'proof_and_script':{'proof_sha256':sha(HERE/'approximation_frontier.md'),'verification_script_sha256':sha(HERE/'verify_frontier.py')},
        'pdf':{'pages':8,'sha256':sha(HERE/'output/pdf/common_reward_regret_draft.pdf'),'visual_status':p.get('visual_review_status')},
        'math_helper_source':{'original_sha256':sha(BASE/'submission_draft_2026-10-15/math_typesetting.py'),
                            'local_sha256':sha(HERE/'math_typesetting.py'),
                            'local_changes':'accept whitespace after sqrt, normalize le/ge aliases and lvert/rvert for mathtext'},
        'tmp_scope':'raster QA pages and transparent layout placeholders excluded from artifact manifest'}
save('final_integrity_check.json',result)
files=[p for p in HERE.rglob('*') if p.is_file() and 'tmp' not in p.relative_to(HERE).parts
       and p.name!='artifact_manifest.json' and '__pycache__' not in p.parts]
save('artifact_manifest.json',{'date':'2026-10-19','status':result['status'],'file_count':len(files),
     'files':{p.relative_to(HERE).as_posix():{'sha256':sha(p),'size':p.stat().st_size} for p in sorted(files)}})
print(json.dumps({k:v for k,v in result.items() if k not in ['checks','math_helper_source','proof_and_script']},ensure_ascii=False,indent=2))
if not all(checks.values()):raise SystemExit('Final checks failed')
