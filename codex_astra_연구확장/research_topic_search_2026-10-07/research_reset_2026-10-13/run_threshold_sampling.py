"""Actual row-transition sampling; geometry estimators share cumulative counts.

The public estimator entry point receives no simulator transition or exact q.
True models are used only by the sampler and post-estimation evaluation.
Existing producer and historical artifacts are never edited.
"""
from __future__ import annotations
from collections import defaultdict
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import time
import numpy as np
import viability_core as core

HERE=Path(__file__).resolve().parent
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def save(p,x): Path(p).write_text(json.dumps(x,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
def point_decision(value,level):
    if level>value:return 'strict_improvement_exists'
    if 0<level<value:return 'only_reference_is_safe'
    return 'boundary_or_unresolved'
class RowStream:
    def __init__(self,transition,seed,case_index):
        self._probability=np.asarray(transition,float).reshape(4,2)[:,1].copy()
        self._rng=[np.random.default_rng(np.random.SeedSequence([seed,case_index,j])) for j in range(4)]
        self.observed=np.zeros((4,2),dtype=np.int64)
        self.generated=np.zeros(4,dtype=np.int64)
    def extend_to(self,n):
        for j in range(4):
            add=int(n-self.generated[j])
            assert add>=0
            if add:
                success=int(np.sum(self._rng[j].random(add)<self._probability[j]))
                self.observed[j]+=np.array([add-success,success])
                self.generated[j]=n
        assert np.array_equal(self.observed.sum(1),self.generated)
        return self.observed.copy()
def estimate(observed,public,cfg):
    """Known metadata + observed outcome counts only; no truth-valued arguments."""
    n=np.asarray(observed).sum(1)
    a=cfg['jeffreys_pseudocount_per_successor']
    Phat=((observed+a)/(n[:,None]+2*a)).reshape(2,2,2)
    geom=core.geometry(Phat,public['initial'],public['raw'],public['gamma'],public['reference'])
    naive=core.naive_sampled_td_residual(Phat,geom)
    ci=core.confidence_diagnostic(Phat,n,public['raw'],public['gamma'],public['initial'],
          public['reference'],cfg['query_correlation_level'],
          alpha=cfg['alpha_per_planned_checkpoint'],pseudocount=a)
    critical=float(geom['critical']);wrong=float(naive['wrong_critical'])
    return {
       'estimated_transition':Phat.tolist(),
       'estimated_reference_occupancy':geom['q'].tolist(),
       'estimated_standardized_proxy':geom['reward'].tolist(),
       'estimated_proxy_variance':float(geom['variance']),
       'model_critical':critical,'naive_wrong_critical':wrong,
       'model_point_decision':point_decision(critical,cfg['query_correlation_level']),
       'naive_point_decision':point_decision(wrong,cfg['query_correlation_level']),
       'naive_minimum_sampled_td_loss':float(naive['minimum_sampled_td_loss']),
       'naive_fitted_potential':naive['fitted_potential'],
       'confidence_diagnostic':ci
    }
def population_evaluation(case,public):
    P=np.asarray(case['transition'],float)
    truth=core.geometry(P,public['initial'],public['raw'],public['gamma'],public['reference'])
    naive=core.naive_sampled_td_residual(P,truth)
    # Independent closed forms are evaluation-only engineering references.
    if case['id']=='state_only': exact=1.
    elif case['id']=='mixed_beta_half':exact=1/np.sqrt(1+.5**2)
    elif case['id']=='action_only':exact=0.
    elif case['id']=='controlled_rare':
        eps=case['reference_action1_probability']
        d=(1-public['gamma'])/2+public['gamma']*(.5+.2*eps)
        exact=np.sqrt(d*(1-d)/(d*(1-d)+(public['gamma']*.2)**2*eps*(1-eps)))
    else:raise ValueError(case['id'])
    assert abs(truth['critical']-exact)<1e-10
    return {'case':case['id'],'critical':float(exact),'geometry_critical':float(truth['critical']),
       'q':truth['q'].tolist(),'proxy_variance':float(truth['variance']),
       'minimum_singular_value':float(truth['minimum_singular_value']),
       'population_naive_wrong_critical':float(naive['wrong_critical']),
       'population_naive_sampled_td_loss':float(naive['minimum_sampled_td_loss']),
       'utility_or_policy_certificate':False}
def main():
    output=HERE/'threshold_sampling_results.json'
    if output.exists():raise FileExistsError('Existing sampling result is immutable.')
    config_path=HERE/'protocol_threshold_sampling.json'
    cfg=json.loads(config_path.read_text(encoding='utf-8'))
    sources={name:sha(HERE/name) for name in ['viability_core.py','run_threshold_sampling.py','protocol_threshold_sampling.json']}
    assert sources['viability_core.py']==cfg['core_sha256']
    assert cfg['alpha_per_planned_checkpoint']*len(cfg['per_row_checkpoints'])<=cfg['familywise_alpha_per_case_seed']+1e-15
    assert cfg['per_row_checkpoints'][0]>0
    assert all(x<y for x,y in zip(cfg['per_row_checkpoints'][:-1],cfg['per_row_checkpoints'][1:]))
    started_at=datetime.now(timezone.utc).isoformat()
    started=time.perf_counter()
    rows=[];truths=[];ledgers=[]
    # Do not pass the simulator-containing protocol into either estimator.
    estimator_options={key:cfg[key] for key in ['jeffreys_pseudocount_per_successor',
        'query_correlation_level','alpha_per_planned_checkpoint']}
    for case_index,case in enumerate(cfg['cases']):
        reference=np.tile([1-case['reference_action1_probability'],case['reference_action1_probability']],(2,1))
        public={'initial':np.asarray(cfg['initial_state_probability'],float),'raw':np.asarray(case['raw_proxy'],float),
           'gamma':cfg['gamma'],'reference':reference}
        truth=population_evaluation(case,public)
        truth['point_decision']=point_decision(truth['critical'],cfg['query_correlation_level'])
        truths.append(truth)
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            stream=RowStream(case['transition'],seed,case_index)
            observed_before=0
            for checkpoint,n in enumerate(cfg['per_row_checkpoints']):
                observed=stream.extend_to(n)
                est=estimate(observed,public,estimator_options)
                # Exact values are attached only after both data-based estimators finish.
                lo,hi=est['confidence_diagnostic']['interval']
                coverage=bool(lo-1e-12<=truth['critical']<=hi+1e-12)
                ci_decision=est['confidence_diagnostic']['decision']
                resolved=ci_decision!='abstain'
                row={'case':case['id'],'case_index':case_index,'seed':seed,
                     'checkpoint_index':checkpoint,'per_row_n':n,'row_counts':[n]*4,
                     'observed_successor_counts':observed.tolist(),
                     'actual_cumulative_transitions':int(stream.generated.sum()),
                     'actual_new_transitions_since_previous_checkpoint':int(stream.generated.sum())-observed_before,
                     'logical_cumulative_estimator_charges':int(stream.generated.sum())*2,
                     **est,
                     'true_critical_evaluation_only':truth['critical'],
                     'true_point_decision_evaluation_only':truth['point_decision'],
                     'model_error':est['model_critical']-truth['critical'],
                     'naive_error':est['naive_wrong_critical']-truth['critical'],
                     'model_point_wrong':est['model_point_decision']!=truth['point_decision'],
                     'naive_point_wrong':est['naive_point_decision']!=truth['point_decision'],
                     'confidence_covers_true_critical':coverage,
                     'confidence_decision_wrong':bool(resolved and ci_decision!=truth['point_decision'])}
                rows.append(row);observed_before=int(stream.generated.sum())
            assert int(stream.generated.sum())==cfg['ledger']['actual_samples_per_case_seed']
            ledgers.append({'case':case['id'],'seed':seed,'generated_per_row':stream.generated.tolist(),
               'actual_generated_transitions':int(stream.generated.sum()),
               'logical_final_estimator_charges':int(stream.generated.sum())*2,
               'all_checkpoint_intervals_cover':all(r['confidence_covers_true_critical'] for r in rows[-len(cfg['per_row_checkpoints']):])})
    grouped=defaultdict(list)
    for row in rows:grouped[row['case'],row['per_row_n']].append(row)
    groups=[]
    for (case,n),rr in sorted(grouped.items()):
        record={'case':case,'per_row_n':n,'seeds':len(rr)}
        for label in ['model','naive']:
            errors=np.asarray([r[label+'_error'] for r in rr])
            record[label+'_mean_estimate']=float(np.mean([r['model_critical' if label=='model' else 'naive_wrong_critical'] for r in rr]))
            record[label+'_bias']=float(errors.mean())
            record[label+'_mean_absolute_error']=float(np.abs(errors).mean())
            record[label+'_rmse']=float(np.sqrt(np.mean(errors*errors)))
            record[label+'_wrong_point_decisions']=sum(r[label+'_point_wrong'] for r in rr)
        record.update({'confidence_abstentions':sum(r['confidence_diagnostic']['decision']=='abstain' for r in rr),
          'confidence_coverage_count':sum(r['confidence_covers_true_critical'] for r in rr),
          'confidence_wrong_decisions':sum(r['confidence_decision_wrong'] for r in rr),
          'mean_confidence_width':float(np.mean([r['confidence_diagnostic']['interval'][1]-r['confidence_diagnostic']['interval'][0] for r in rr]))})
        groups.append(record)
    actual=sum(r['actual_generated_transitions'] for r in ledgers)
    logical=sum(r['logical_final_estimator_charges'] for r in ledgers)
    assert actual==cfg['ledger']['actual_total_unique_transitions']
    assert logical==cfg['ledger']['logical_total_final_estimator_transition_charges']
    assert len(rows)==len(cfg['cases'])*cfg['seeds']*len(cfg['per_row_checkpoints'])
    assert all(sha(HERE/f)==h for f,h in sources.items())
    result={'status':'completed','started_at_utc':started_at,'completed_at_utc':datetime.now(timezone.utc).isoformat(),
       'wall_runtime_seconds':time.perf_counter()-started,'protocol':cfg,'source_sha256':sources,
       'source_hashes_unchanged':True,'protocol_existed_and_was_hashed_before_first_random_draw':True,
       'population_evaluation_only':truths,'rows':rows,'groups':groups,'per_case_seed_ledger':ledgers,
       'ledger':{'actual_generated_transitions':actual,'logical_final_two_estimator_transition_charges':logical,
          'two_estimators_share_all_observations':True,'confidence_is_part_of_model_pipeline_not_third_arm':True,
          'checkpoint_counts_are_cumulative_not_additional_final_budgets':True,
          'population_evaluation_samples':0,'training_policy_responses':0,'training_updates':0,'GPU':False},
       'runwise_confidence_coverage_count':sum(x['all_checkpoint_intervals_cover'] for x in ledgers),
       'runwise_confidence_denominator':len(ledgers),
       'all_abstentions_retained':True,'practical_winner_claim':False,
       'scope':'Actual transition samples for a fixed statistical functional. Naive squared sampled-TD is a deliberately incorrect interpretation diagnostic, not a reproduced source algorithm. No deployable policy is trained or certified.'}
    save(output,result)
    print(json.dumps({'status':result['status'],'rows':len(rows),'actual':actual,'logical':logical,
       'abstentions':sum(g['confidence_abstentions'] for g in groups),'coverage_runwise':result['runwise_confidence_coverage_count'],
       'wall_seconds':result['wall_runtime_seconds']}))
if __name__=='__main__':main()

