"""Preserved-data exploratory analysis and frozen fresh-seed confirmation.

No original file is modified. Each confidence construction uses exactly the
same observed counts. Both confidence outputs belong to one model pipeline.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import run_threshold_sampling as original
import two_state_interval as interval

HERE=Path(__file__).resolve().parent
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def public_from(case,cfg):
    eps=case['reference_action1_probability']
    return {'initial':np.asarray(cfg['initial_state_probability'],float),
       'raw':np.asarray(case['raw_proxy'],float),'gamma':cfg['gamma'],
       'reference':np.tile([1-eps,eps],(2,1))}
def interval_from(observed,public,level,alpha):
    # No true transition, true occupancy or true threshold is an argument.
    return interval.diagnose(observed,public['raw'],public['reference'],
             public['initial'],public['gamma'],level,alpha=alpha)
def attach_evaluation(row,truth,newci):
    lower,upper=newci['interval']
    row={**row,'two_state_confidence':newci}
    row['two_state_confidence_covers']=bool(lower-1e-12<=truth['critical']<=upper+1e-12)
    row['two_state_confidence_false_decision']=bool(newci['decision']!='abstain' and newci['decision']!=truth['point_decision'])
    return row
def summarize(rows,checkpoints):
    bygroup=defaultdict(list);byrun=defaultdict(list)
    for r in rows:
        bygroup[r['case'],r['per_row_n']].append(r)
        byrun[r['case'],r['seed']].append(r)
    groups=[]
    for (case,n),rr in sorted(bygroup.items()):
        g={'case':case,'per_row_n':n,'seeds':len(rr),
           'model_wrong_point_decisions':sum(r['model_point_wrong'] for r in rr),
           'naive_wrong_point_decisions':sum(r['naive_point_wrong'] for r in rr)}
        for name,field in [('general','confidence_diagnostic'),('two_state','two_state_confidence')]:
            ci=[r[field] for r in rr]
            certified=sum(x['decision']!='abstain' for x in ci)
            false=sum(x['decision']!='abstain' and x['decision']!=r['true_point_decision_evaluation_only'] for r,x in zip(rr,ci))
            coverage=sum(x['interval'][0]-1e-12<=r['true_critical_evaluation_only']<=x['interval'][1]+1e-12 for r,x in zip(rr,ci))
            g[name]={'certified_count':int(certified),'certified_fraction':certified/len(rr),
               'abstentions':len(rr)-certified,'false_certificates':int(false),'coverage_count':int(coverage),
               'mean_interval_width':float(np.mean([x['interval'][1]-x['interval'][0] for x in ci]))}
        groups.append(g)
    runstats=[]
    for (case,seed),rr in sorted(byrun.items()):
        rr=sorted(rr,key=lambda r:r['per_row_n'])
        assert [r['per_row_n'] for r in rr]==checkpoints
        item={'case':case,'seed':seed}
        for name,field in [('general','confidence_diagnostic'),('two_state','two_state_confidence')]:
            first=next((r for r in rr if r[field]['decision']!='abstain'),None)
            item[name]={'all_planned_intervals_cover':all(r[field]['interval'][0]-1e-12<=r['true_critical_evaluation_only']<=r[field]['interval'][1]+1e-12 for r in rr),
               'any_false_certificate':any(r[field]['decision']!='abstain' and r[field]['decision']!=r['true_point_decision_evaluation_only'] for r in rr),
               'first_certified_per_row_n':None if first is None else first['per_row_n'],
               'first_certified_total_checkpoint_samples':None if first is None else 4*first['per_row_n'],
               'first_certified_decision':None if first is None else first[field]['decision'],
               'actual_final_samples_are_not_early_stopped':4*checkpoints[-1]}
        runstats.append(item)
    case_stats=[]
    for case in sorted(set(r['case'] for r in rows)):
        rr=[r for r in runstats if r['case']==case];entry={'case':case,'seeds':len(rr)}
        for name in ['general','two_state']:
            firsts=[r[name]['first_certified_per_row_n'] for r in rr]
            histogram={str(n):sum(x==n for x in firsts) for n in checkpoints}
            histogram['never']=sum(x is None for x in firsts)
            entry[name]={'runwise_planned_interval_coverage_count':sum(r[name]['all_planned_intervals_cover'] for r in rr),
               'runs_with_false_certificate':sum(r[name]['any_false_certificate'] for r in rr),
               'first_certification_per_row_histogram':histogram,
               'retains_never_certified_runs':True}
        case_stats.append(entry)
    return groups,runstats,case_stats
def exploratory(cfg,hashes):
    prior=read(HERE/'threshold_sampling_results.json')
    cases={c['id']:c for c in cfg['cases']}
    truths={t['case']:t for t in prior['population_evaluation_only']}
    rows=[]
    for r in prior['rows']:
        public=public_from(cases[r['case']],cfg)
        ci=interval_from(np.asarray(r['observed_successor_counts']),public,
             cfg['query_correlation_level'],cfg['alpha_per_planned_checkpoint'])
        rows.append(attach_evaluation(r,truths[r['case']],ci))
    groups,runs,case_stats=summarize(rows,cfg['per_row_checkpoints'])
    result={'status':'completed','analysis_type':'post-hoc new method on preserved original observations',
       'not_independent_confirmation':True,'same_recorded_counts':True,'source_sha256':hashes,
       'rows':rows,'groups':groups,'runwise_metrics':runs,'case_metrics':case_stats,
       'additional_generated_transitions':0,'additional_logical_transition_charge':0,
       'original_dataset_actual_samples':prior['ledger']['actual_generated_transitions'],
       'confidence_alpha_per_checkpoint':cfg['alpha_per_planned_checkpoint'],
       'familywise_confidence_scope':'Five fixed checkpoints within one case-seed run only',
       'source_hashes_unchanged':all(sha(HERE/f)==h for f,h in hashes.items())}
    assert result['source_hashes_unchanged']
    save(HERE/cfg['outputs']['exploratory'],result)
    return result
def confirm(cfg,hashes):
    started=time.perf_counter();at=datetime.now(timezone.utc).isoformat()
    rows=[];truths=[];ledgers=[]
    options={key:cfg[key] for key in ['jeffreys_pseudocount_per_successor','query_correlation_level','alpha_per_planned_checkpoint']}
    for case_index,case in enumerate(cfg['cases']):
        public=public_from(case,cfg)
        truth=original.population_evaluation(case,public)
        truth['point_decision']=original.point_decision(truth['critical'],cfg['query_correlation_level'])
        truths.append(truth)
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            stream=original.RowStream(case['transition'],seed,case_index)
            previous=0
            for index,n in enumerate(cfg['per_row_checkpoints']):
                observed=stream.extend_to(n)
                est=original.estimate(observed,public,options)
                ci=interval_from(observed,public,cfg['query_correlation_level'],cfg['alpha_per_planned_checkpoint'])
                # Exact evaluation fields are appended only after inference.
                general=est['confidence_diagnostic']
                row={'case':case['id'],'case_index':case_index,'seed':seed,'checkpoint_index':index,
                   'per_row_n':n,'row_counts':[n]*4,'observed_successor_counts':observed.tolist(),
                   'actual_cumulative_transitions':int(stream.generated.sum()),
                   'actual_new_transitions_since_previous_checkpoint':int(stream.generated.sum())-previous,
                   'logical_cumulative_estimator_charges':int(stream.generated.sum())*2,**est,
                   'true_critical_evaluation_only':truth['critical'],
                   'true_point_decision_evaluation_only':truth['point_decision'],
                   'model_error':est['model_critical']-truth['critical'],
                   'naive_error':est['naive_wrong_critical']-truth['critical'],
                   'model_point_wrong':est['model_point_decision']!=truth['point_decision'],
                   'naive_point_wrong':est['naive_point_decision']!=truth['point_decision'],
                   'confidence_covers_true_critical':bool(general['interval'][0]-1e-12<=truth['critical']<=general['interval'][1]+1e-12),
                   'confidence_decision_wrong':bool(general['decision']!='abstain' and general['decision']!=truth['point_decision'])}
                rows.append(attach_evaluation(row,truth,ci));previous=int(stream.generated.sum())
            assert previous==cfg['ledger']['actual_samples_per_case_seed']
            ledgers.append({'case':case['id'],'seed':seed,'generated_per_row':stream.generated.tolist(),
              'actual_generated_transitions':previous,'logical_final_two_estimator_charge':2*previous})
    groups,runs,case_stats=summarize(rows,cfg['per_row_checkpoints'])
    actual=sum(r['actual_generated_transitions'] for r in ledgers);logical=sum(r['logical_final_two_estimator_charge'] for r in ledgers)
    assert actual==cfg['ledger']['actual_total_unique_transitions']
    assert logical==cfg['ledger']['logical_total_final_estimator_transition_charges']
    assert all(sha(HERE/f)==h for f,h in hashes.items())
    result={'status':'completed','analysis_type':'frozen fresh-seed confirmation','started_at_utc':at,
       'completed_at_utc':datetime.now(timezone.utc).isoformat(),'wall_runtime_seconds':time.perf_counter()-started,
       'protocol':cfg,'source_sha256':hashes,'source_hashes_unchanged':True,
       'protocol_hashed_before_first_confirmation_draw':True,
       'population_evaluation_only':truths,'rows':rows,'groups':groups,
       'runwise_metrics':runs,'case_metrics':case_stats,'per_case_seed_ledger':ledgers,
       'ledger':{'actual_generated_transitions':actual,'logical_final_two_estimator_transition_charges':logical,
          'confidence_outputs_share_the_model_pipeline':True,'extra_transition_queries_for_confidence':0,
          'population_evaluation_samples':0,'policy_responses':0,'policy_updates':0,'GPU':False},
       'retains_all_abstentions':True,'practical_learning_winner_claim':False,
       'scope':'Four fixed constructed two-state cases; planned-checkpoint confidence is per case-seed, not joint across all runs. First certificate time is not actual early-stopping cost.'}
    save(HERE/cfg['outputs']['confirmation'],result)
    return result
def main():
    cfg=read(HERE/'protocol_interval_confirmation.json')
    for filename in cfg['outputs'].values():
        if (HERE/filename).exists():raise FileExistsError('Preserve existing '+filename)
    for name,h in cfg['fixed_source_sha256'].items():assert sha(HERE/name)==h
    hashes={**cfg['fixed_source_sha256'],
       'protocol_interval_confirmation.json':sha(HERE/'protocol_interval_confirmation.json'),
       'run_interval_confirmation.py':sha(__file__)}
    old=read(HERE/'protocol_threshold_sampling.json')
    for name in ['cases','gamma','initial_state_probability','per_row_checkpoints','alpha_per_planned_checkpoint','query_correlation_level','jeffreys_pseudocount_per_successor']:
        assert cfg[name]==old[name]
    oldseeds=set(range(old['seed_base'],old['seed_base']+old['seeds']))
    newseeds=set(range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']))
    assert oldseeds.isdisjoint(newseeds)
    assert len(cfg['per_row_checkpoints'])*cfg['alpha_per_planned_checkpoint']<=cfg['familywise_alpha_per_case_seed']+1e-15
    exp=exploratory(cfg,hashes)
    result=confirm(cfg,hashes)
    assert all(sha(HERE/f)==h for f,h in hashes.items())
    print(json.dumps({'status':'completed','exploratory_rows':len(exp['rows']),'confirmation_rows':len(result['rows']),
       'new_actual_samples':result['ledger']['actual_generated_transitions'],
       'logical_samples':result['ledger']['logical_final_two_estimator_transition_charges'],
       'case_metrics':result['case_metrics'],'wall_seconds':result['wall_runtime_seconds']}))
if __name__=='__main__':main()

