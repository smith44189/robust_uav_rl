"""Read-only reinterpretation of the frozen calibration experiment.

Reads saved JSON/checkpoint records only. Does not import source experiment
modules, replay observations, execute LPs, or generate environment data.
All new artifacts live beside this script, outside the frozen source folder.
"""
from pathlib import Path
from collections import Counter
import gzip
import hashlib
import json
import math

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'calibration_robustness_2026-10-14'


def read(p): return json.loads(p.read_text(encoding='utf-8'))
def write(p,x): p.write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()


def snapshot():
    files={}
    for p in sorted(SOURCE.rglob('*')):
        if p.is_file():
            stat=p.stat()
            files[p.relative_to(SOURCE).as_posix()]=dict(size=stat.st_size,mtime_ns=stat.st_mtime_ns,sha256=sha(p))
    dirs={p.relative_to(SOURCE).as_posix():p.stat().st_mtime_ns for p in SOURCE.rglob('*') if p.is_dir()}
    return dict(files=files,directories_mtime_ns=dirs,root_mtime_ns=SOURCE.stat().st_mtime_ns,file_count=len(files))


def span(values):
    values=list(values)
    return dict(minimum=min(values),maximum=max(values)) if values else None


def main():
    before=snapshot()
    write(ROOT/'source_snapshot_before.json',before)
    result=read(SOURCE/'run_01/results.json')
    protocol=read(SOURCE/'protocol_calibration_learning.json')
    preflight=read(SOURCE/'population_preflight.json')
    source_rows=result['rows']
    indexed={(r['case_index'],r['seed'],r['row_budget'],r['method']):r for r in source_rows}
    widths={r['name']:r['public_phi_prior_halfwidth'] for r in protocol['arms']}
    eta=protocol['learner']['eta']; epsilon=protocol['learner']['performance_epsilon']
    cases=[]; checkpoints=[]
    for p in sorted((SOURCE/'run_01/cases').glob('*.json.gz')):
        saved=json.loads(gzip.decompress(p.read_bytes()))
        case={k:saved[k] for k in ['arm','theta','phi','seed','case_index','final_row_budget',
            'stopped_from_valid_joint_certificate','actual_generated_transitions']}
        case['source_file']=p.relative_to(SOURCE).as_posix()
        width=widths[case['arm']]
        for checkpoint in saved['checkpoints']:
            info=checkpoint['info']; ci=info['confidence']; idx=info['selected_index']
            selected=info['bank'][idx]; cert=selected['certificate']
            budget=checkpoint['row_budget']
            scored=indexed[(case['case_index'],case['seed'],budget,'joint_model_certified')]
            assert cert['joint_certified']==scored['claimed_joint_certificate']
            assert abs(cert['regret_excess_upper']-scored['certificate_regret_excess_upper'])<1e-13
            unclipped=ci['phi_radius']
            expected_radius=(.8/abs(read_normal_amplitude())*
                math.sqrt(math.log(4/protocol['learner']['alpha_per_checkpoint'])/(2*budget))/
                ((math.cos(width)-math.sin(width))/math.sqrt(2)))
            assert abs(unclipped-expected_radius)<1e-12
            fi=ci['phi_interval']; ti=ci['theta_interval']
            row={k:case[k] for k in ['arm','theta','phi','seed','case_index']}
            row.update(row_budget=budget,phi_prior_halfwidth=width,phi_interval=fi,
                phi_retained_prior_width_fraction=(fi[1]-fi[0])/(2*width),
                phi_interval_equals_full_prior=abs(fi[0]+width)<1e-14 and abs(fi[1]-width)<1e-14,
                phi_unclipped_radius=unclipped,phi_radius_to_prior_halfwidth=unclipped/width,
                theta_interval=ti,theta_interval_width=ti[1]-ti[0],
                unit_contrast_radius=ci['unit_contrast_radius'],
                selected_candidate=selected['name'],safety_certified=cert['safety_certified'],
                joint_certified=cert['joint_certified'],safety_lower=cert['safety_lower'],
                safety_margin_fraction=(cert['safety_lower']+eta)/eta,
                excess_upper=cert['regret_excess_upper'],
                population_excess_lower=scored['regret_excess_lower'],
                population_excess_upper=scored['regret_excess_upper'],
                observed_rectangle_covered=checkpoint['evaluation_only_rectangle_covered'])
            worst=max(enumerate(info['cells']),key=lambda x:x[1]['candidate_cell_scores'][idx]['excess_upper'])
            j,cell=worst; score=cell['candidate_cell_scores'][idx]
            assert abs(score['regret_upper']-cell['optimum_lower']-row['excess_upper'])<1e-12
            row['active_certificate_cell']=dict(index=j,theta_interval=cell['theta_interval'],
                phi_interval=cell['phi_interval'],candidate_regret_upper=score['regret_upper'],
                full_same_eta_optimum_lower=cell['optimum_lower'],
                continuum_angle_allowance=score['angle_allowance'])
            checkpoints.append(row)
        case['checkpoints']=len(saved['checkpoints'])
        cases.append(case)
    assert len(cases)==48 and len(checkpoints)==156
    assert sum(x['actual_generated_transitions'] for x in cases)==114819072
    tight=[r for r in checkpoints if r['arm']=='tight']
    wide_last=[r for r in checkpoints if r['arm']=='wide' and r['row_budget']==1048576]
    contraction=[]
    for arm in ['tight','wide']:
        for n in protocol['row_budgets']:
            rows=[r for r in checkpoints if r['arm']==arm and r['row_budget']==n]
            if not rows: continue
            contraction.append(dict(arm=arm,row_budget=n,executed_looks=len(rows),
                full_prior_intervals=sum(r['phi_interval_equals_full_prior'] for r in rows),
                radius=span(r['phi_unclipped_radius'] for r in rows),
                radius_to_prior=span(r['phi_radius_to_prior_halfwidth'] for r in rows),
                retained_width=span(r['phi_retained_prior_width_fraction'] for r in rows)))
    signs=[]
    for theta in [-.08,.08]:
        rr=[r for r in checkpoints if r['arm']=='tight' and r['theta']==theta and r['row_budget']==32768]
        cc=[r for r in cases if r['arm']=='tight' and r['theta']==theta]
        assert len(rr)==len(cc)==12
        signs.append(dict(theta=theta,runs=12,
            stop_budgets=dict(Counter(r['final_row_budget'] for r in cc)),
            safety_certified_at_32768=sum(r['safety_certified'] for r in rr),
            joint_certified_at_32768=sum(r['joint_certified'] for r in rr),
            excess_upper_at_32768=span(r['excess_upper'] for r in rr),
            theta_width_at_32768=span(r['theta_interval_width'] for r in rr),
            unit_radius_at_32768=span(r['unit_contrast_radius'] for r in rr),
            candidate_names_at_32768=dict(Counter(r['selected_candidate'] for r in rr)),
            active_cell_candidate_regret_upper=span(r['active_certificate_cell']['candidate_regret_upper'] for r in rr),
            active_cell_optimum_lower=span(r['active_certificate_cell']['full_same_eta_optimum_lower'] for r in rr),
            actual_excess_upper_at_32768=span(r['population_excess_upper'] for r in rr)))
    matched=[]
    for theta in [-.08,.08]:
        for arm in ['tight','wide']:
            cc=[r for r in cases if r['arm']==arm and r['theta']==theta and r['phi']==0]
            rr=[r for r in result['final_rows'] if r['arm']==arm and r['theta_evaluation_only']==theta
                and r['phi_evaluation_only']==0 and r['method']=='joint_model_certified']
            same_n=[r for r in checkpoints if r['arm']==arm and r['theta']==theta and r['phi']==0 and r['row_budget']==32768]
            matched.append(dict(theta=theta,true_phi=0.,arm=arm,runs=len(cc),
                final_joint_certified=sum(r['valid_finite_joint_certified'] for r in rr),
                final_actual_safe=sum(r['actual_safe'] for r in rr),
                final_population_joint_success=sum(r['population_joint_sufficient_success'] for r in rr),
                final_budgets=dict(Counter(r['final_row_budget'] for r in cc)),
                joint_certified_at_common_32768=sum(r['joint_certified'] for r in same_n),
                common_checkpoint_runs=len(same_n),
                matched_raw_observations=False))
    pf=[]
    for r in preflight['rows']:
        arm='tight' if r['prior_phi_halfwidth']==widths['tight'] else 'wide'
        sel=next(x for x in r['bank'] if x['name']==r['selected'])
        actual=[x for x in checkpoints if x['arm']==arm and x['theta']==r['theta_evaluation_only']
                and x['phi']==r['phi_evaluation_only'] and x['row_budget']==r['expected_row_count']]
        predicted=sel['certificate']['joint_certified']
        pf.append(dict(arm=arm,theta=r['theta_evaluation_only'],phi=r['phi_evaluation_only'],
            row_budget=r['expected_row_count'],expected_joint_certified=predicted,
            expected_excess_upper=sel['certificate']['regret_excess_upper'],
            actual_repetitions=len(actual),actual_joint_certified=sum(x['joint_certified'] for x in actual),
            matching_joint_outcomes=sum(x['joint_certified']==predicted for x in actual)))
    groupcounts=Counter((r['arm'],r['theta'],r['phi']) for r in cases)
    oldchecks=read(SOURCE/'normal_hard_pair_same_family_checks.json')
    rows_by_method=[]
    for arm in ['tight','wide']:
        for method in protocol['methods']:
            rr=[r for r in result['final_rows'] if r['arm']==arm and r['method']==method]
            rows_by_method.append(dict(arm=arm,method=method,runs=len(rr),actual_safe=sum(x['actual_safe'] for x in rr),
                valid_joint=sum(x['valid_finite_joint_certified'] for x in rr),
                population_joint=sum(x['population_joint_sufficient_success'] for x in rr)))
    analysis=dict(status='passed_read_only_reanalysis',date='2026-10-16',
        source_files=before['file_count'],runs=len(cases),distinct_prior_theta_phi_conditions=len(groupcounts),
        distinct_true_theta_phi_models=len({(r['theta'],r['phi']) for r in cases}),
        seeds_per_condition=sorted(set(groupcounts.values())),executed_checkpoints=len(checkpoints),
        saved_environment_observations=114819072,new_environment_observations=0,
        scope='Saved-result interpretation only; no raw-RNG replay, certification LP solve, or theorem/constants rederivation.',
        phi_contraction=contraction,
        tight_all_intervals_unchanged_prior=all(r['phi_interval_equals_full_prior'] for r in tight),
        tight_unclipped_radius_to_prior=span(r['phi_radius_to_prior_halfwidth'] for r in tight),
        wide_final_retained_width_fraction=span(r['phi_retained_prior_width_fraction'] for r in wide_last),
        tight_minimum_safety_margin_fraction=min(r['safety_margin_fraction'] for r in tight),
        observed_coverage=sum(r['observed_rectangle_covered'] for r in checkpoints),
        sign_effect=signs,matched_phi_zero=matched,preflight_overlap=pf,
        preflight_points=len(pf),preflight_distinct_model_prior_conditions=len({(r['arm'],r['theta'],r['phi']) for r in pf}),
        preflight_compared_outcomes=sum(r['actual_repetitions'] for r in pf),
        preflight_matching_outcomes=sum(r['matching_joint_outcomes'] for r in pf),
        methods=rows_by_method,
        lower_constant_diagnostics_from_existing_record=dict(
            maximum_KL_to_analytic_upper=oldchecks['max_kl_bound_ratio'],
            maximum_axial_transport_to_analytic_upper=oldchecks['max_alpha_transport_bound_ratio'],
            newly_recomputed=False),
        cases=cases,checkpoints=checkpoints)
    assert analysis['tight_all_intervals_unchanged_prior']
    write(ROOT/'reanalysis.json',analysis)
    after=snapshot()
    unchanged=before==after
    write(ROOT/'source_preservation.json',dict(status='passed' if unchanged else 'failed',
        exact_file_hash_size_mtime_and_directory_mtime_preserved=unchanged,
        file_count_before=before['file_count'],file_count_after=after['file_count'],
        no_import_of_source_experiment_modules=True,no_source_writes=True,new_environment_observations=0))
    assert unchanged
    print(json.dumps({k:v for k,v in analysis.items() if k not in ['cases','checkpoints','methods']},ensure_ascii=False,indent=2))


def read_normal_amplitude():
    # Direct dot product of public E_BASE[1]=(-.16,-.32,.52,.36) with
    # N_AXIS=(-6.5,-10.5,10.5,6.5)/sqrt(305), read from the original
    # orientation_policy_core.py. No source module is imported.
    return math.sqrt(61/125)


if __name__=='__main__': main()
