"""Seal the completed bounded screen without changing experiment artifacts."""
from pathlib import Path
import json
import re
import hashlib

HERE=Path(__file__).resolve().parent


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    inventory=HERE/'artifact_inventory_learning_screen_2026-10-13.json'
    if inventory.exists():raise FileExistsError('Existing finalized inventory is immutable')
    for p in HERE.rglob('*.json'):json.loads(p.read_text(encoding='utf-8'))
    for label in ['run_01','diagnostic_02']:
        provenance=json.loads((HERE/label/'provenance.json').read_text(encoding='utf-8'))
        assert all(sha(HERE/name)==digest for name,digest in provenance['source_hashes'].items())
    report=next(HERE.glob('*2026-10-13.md'))
    local=[x for x in re.findall(r'\]\(([^)]+)\)',report.read_text(encoding='utf-8')) if not x.startswith('https://')]
    assert all((HERE/name).is_file() for name in local)
    decision=json.loads((HERE/'final_decision.json').read_text(encoding='utf-8'))
    assert decision['complete_known_generated_next_state_transitions']==13179342
    assert decision['complete_known_logical_final_arm_charges']==37386240
    assert not decision['three_month_topic_selected']
    check={'status':'passed','date':'2026-10-13','main_and_diagnostic_source_hashes_unchanged':True,
           'report_local_links_checked':len(local),'scientific_figures_visually_checked':True,
           'completed_requested_screening_steps':3,'current_heuristic_as_primary_contribution':'closed',
           'universal_impossibility_claimed':False,'novelty_or_three_month_topic_selected':False,
           'independent_population_primal_dual_raw_results_audit':'independent_validation.json',
           'exact_fresh_sampler_replay_audit':'timing_replay_results.json',
           'old_frozen_artifacts_modified':False,
           'complete_generated_transition_count':decision['complete_known_generated_next_state_transitions'],
           'complete_logical_transition_charges':decision['complete_known_logical_final_arm_charges']}
    (HERE/'final_integrity_check.json').write_text(json.dumps(check,indent=2),encoding='utf-8')
    paths=sorted(p for p in HERE.rglob('*') if p.is_file() and '__pycache__' not in p.parts and p!=inventory)
    hashes={str(p.relative_to(HERE)).replace('\\','/'):sha(p) for p in paths}
    inventory.write_text(json.dumps({'date':'2026-10-13','files':len(paths),'scope':'Completed3-step bounded screen, standard theory, full-occupancy numerical certificates, frozen fixed-budget main experiment, separate difficulty diagnostic, timing replays, literature audit. No topic/novelty acceptance claim.','sha256':hashes},indent=2,ensure_ascii=False),encoding='utf-8')
    assert all(sha(HERE/name)==digest for name,digest in hashes.items())
    print(json.dumps({'status':'sealed','files':len(paths),'report_links':len(local),'actual_generated_transitions':13179342,'logical_transition_charges':37386240}))


if __name__=='__main__':main()
