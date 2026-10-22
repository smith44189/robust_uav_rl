"""Raw/CI/stopping/full-comparator audit of unknown calibration learning.

Never imports calibration_core, structured_certificate or either runner.
The analytic interval helper authored and preflighted by this auditor is a
shared dependency; its recomputation is not claimed as a second independent
interval algorithm. All population, model CI and LP algebra are independent.
"""
from __future__ import annotations
import concurrent.futures
import gzip
import hashlib
import importlib.util
import json
from pathlib import Path
import time
import numpy as np
from calibration_interval_helpers import transition_intervals,occupancy_interval

HERE=Path(__file__).resolve().parent;RUN=HERE/'run_01'
PRIOR=HERE.parent/'geometry_certification_2026-10-14'
spec=importlib.util.spec_from_file_location('independent_structured_audit',PRIOR/'audit_structured_learning.py')
previous=importlib.util.module_from_spec(spec);spec.loader.exec_module(previous)
independent=previous.independent
q,D,v=previous.q,previous.D,previous.v
g,baxis,k=previous.g,previous.baxis,previous.k
n,m,e=previous.n,previous.m,previous.e
state,E0=previous.state,previous.E0
ell,high=.5**.5,.9;gamma=.8;GUARD=2e-8
Ap=np.outer(n,n)+np.outer(m,m);Bp=np.outer(n,m)-np.outer(m,n)
At=np.outer(e,e)+np.outer(k,k);Bt=np.outer(k,e)-np.outer(e,k)
Ss=[np.eye(4)-Ap,Ap,Bp];Rs=[np.eye(4)-At,At,Bt]
C=np.empty((3,3,2,2,2))
for i in range(3):
    for j in range(3):
        P=-E0@Ss[j]@Rs[i]/gamma
        if i==j==0:P+=state/gamma
        C[i,j]=P.T.reshape(2,2,2)
amplitude=float(E0[1]@n)
public=previous.public
checks=0;maxima={}


def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def require(value,message):
    global checks
    checks+=1
    if not bool(value):raise AssertionError(message)
def close(a,b,name,tol=2e-10):
    error=float(np.max(abs(np.asarray(a)-np.asarray(b))))
    maxima[name]=max(maxima.get(name,0.),error)
    require(error<=tol,f'{name}: {error} > {tol}')
def model(t,p):return np.einsum('i,j,ijsan->san',[1.,np.cos(t),np.sin(t)],[1.,np.cos(p),np.sin(p)],C)
def context(t,p):return independent.geom(model(t,p),public,gamma)
def support(mu,r):return previous.support(mu,r)
def functions(mu,grid):return previous.utility(mu,grid)


def shared_bound(pi,ti,fi,record):
    recomputed=occupancy_interval(C,pi,ti,fi)
    for key in ['d1_lower','d1_upper','numeric_guard','denominator_lower','occupancy_endpoints']:
        close(recomputed[key],record[key],'analytic shared-helper '+key)
    return np.asarray(recomputed['occupancy_endpoints'])


def score(ctx,pi,ref,cfg):
    result=previous.score(ctx,pi,ref,cfg['eta'],cfg['performance_epsilon'])
    result.pop('population_values_not_exact_optimal_gaps');result['population_values_are_enclosures']=True
    return result
def compare_score(expected,record):
    for key,value in expected.items():
        if isinstance(value,bool):require(record[key]==value,'actual score label '+key)
        else:close(value,record[key],'actual score '+key)


def candidate_cell(pi,ti,fi,grid,cell,record):
    endpoints=shared_bound(pi,ti,fi,record['occupancy_interval'])
    safe_ends=shared_bound(pi,ti,fi,record['safety_occupancy_interval'])
    fl=functions(endpoints,grid).min(0)-GUARD
    Zcand=max(np.linalg.norm(2*(endpoints-q),axis=1))+GUARD
    safety=min(previous.full_min(mu)[0] for mu in safe_ends)-GUARD
    if np.max(abs(np.asarray(pi)-.5))<1e-15:safety=0.
    angles=np.arcsin(grid);allowance=.5*max(np.diff(angles))*(cell['outer_norm']+Zcand)
    ru=float(max(np.asarray(cell['V_upper'])-fl))+allowance
    close(safety,record['safety_lower'],'candidate cell safety')
    close(allowance,record['angle_allowance'],'candidate continuum allowance')
    close(ru,record['regret_upper'],'candidate cell uniform regret')
    close(ru-cell['optimum_lower'],record['excess_upper'],'candidate cell full-optimum gap')
    return safety,ru


def verify_cell(cell,grid,witnesses,bank,anchors,eta):
    ti,fi=cell['theta_interval'],cell['phi_interval']
    trans=transition_intervals(C,ti,fi)
    close(trans['lower'],cell['transitions']['lower'],'rectangle transition lower')
    close(trans['upper'],cell['transitions']['upper'],'rectangle transition upper')
    pmin=np.asarray(trans['lower'])[:,:,1].ravel();pmax=np.asarray(trans['upper'])[:,:,1].ravel()
    indicator=np.asarray([0.,0.,1.,1.])
    A=np.vstack([indicator-gamma*pmax,-(indicator-gamma*pmin)]);rhs=np.asarray([.1,-.1])
    close(A,cell['outer_A'],'outer flow matrix');close(rhs,cell['outer_b'],'outer flow rhs')
    vertex_norm=previous.outer_norm(A,rhs)
    require(vertex_norm<=cell['outer_norm']+2e-10,'outer norm contains all independent vertices')
    require(cell['outer_norm']<=np.sqrt(3)+GUARD+2e-12,'outer norm simplex cap')
    cmax=(np.cos(fi[0])-np.sin(fi[0]))/np.sqrt(2)
    smin=(np.cos(fi[0])+np.sin(fi[0]))/np.sqrt(2)
    vl,vu=np.asarray(cell['V_lower']),np.asarray(cell['V_upper'])
    for j,r in enumerate(grid):
        endpoints=shared_bound(witnesses[j]['policy'],ti,fi,cell['V_lower_witness_intervals'][j])
        lower=max(0.,float(functions(endpoints,[r]).min())-GUARD)
        close(lower,vl[j],'uniform comparator V lower')
        gradient,offset=support(witnesses[j]['occupancy'],r)
        cert=cell['V_upper_duals'][j];weights=np.asarray(cert['weights']);potential=cert['potential']
        require(weights.min()>=-2e-14,'uniform max LP dual signs')
        require(max(gradient-A.T@weights-potential)<=2e-10,'uniform max LP dual feasible')
        upper=float(potential+rhs@weights)+GUARD
        close(upper,cert['bound'],'uniform max LP dual bound')
        cone=max(0.,r*cmax-np.sqrt(1-r*r)*smin)*cell['outer_norm']+GUARD
        close(offset,cert['plane_offset'],'uniform support offset')
        close(cone,cert['cone_bound'],'off-critical cone comparator upper')
        close(max(min(upper+offset+GUARD,cone),lower),vu[j],'uniform comparator V upper')
    candidates=[]
    # Reconstruct the witness upper BEFORE using it to cut the LP. Cell's
    # optimum_lower is not used to determine safety or the upper witness.
    for item,record in zip(bank,cell['candidate_cell_scores']):
        ends=shared_bound(item['policy'],ti,fi,record['occupancy_interval'])
        safe_ends=shared_bound(item['policy'],ti,fi,record['safety_occupancy_interval'])
        fl=functions(ends,grid).min(0)-GUARD
        norm=max(np.linalg.norm(2*(ends-q),axis=1))+GUARD
        safe=min(previous.full_min(mu)[0] for mu in safe_ends)-GUARD
        if item['name']=='reference':safe=0.
        allowance=.5*max(np.diff(np.arcsin(grid)))*(cell['outer_norm']+norm)
        ru=float(max(vu-fl))+allowance
        close(safe,record['safety_lower'],'uniform-safe optimum witness safety')
        close(ru,record['regret_upper'],'uniform-safe optimum witness regret upper')
        close(allowance,record['angle_allowance'],'uniform-safe witness continuum allowance')
        candidates.append((safe,ru))
    feasible=[i for i,(safe,_) in enumerate(candidates) if safe>=-eta]
    best=min(feasible,key=lambda i:(candidates[i][1],i))
    upper=candidates[best][1];floor=vl[-1]-upper
    require(best==cell['certified_safe_witness_index'],'valid eta-safe optimum witness selection')
    close(upper,cell['full_optimum_upper'],'same full-optimum uniform upper')
    close(floor,cell['high_utility_optimum_floor'],'off-critical optimal high-utility floor')
    require(not cell['exact_critical_optimum_conditions_used'],'no false exact-critical optimality cuts')
    rows=[np.r_[row,0.] for row in A];b=list(rhs)
    rows.append(np.r_[np.zeros(4),1.]);b.append(upper)
    if floor>0:rows.append(np.r_[-2*v,0.]);b.append(-floor/high)
    for anchor in anchors:
        for j,r in enumerate(grid):
            gradient,offset=support(anchor,r);rows.append(np.r_[-gradient,-1.]);b.append(offset-vl[j])
        gradient,offset=support(anchor,ell);rows.append(np.r_[-gradient,0.]);b.append(offset+eta)
        if floor>0:
            gradient,offset=support(anchor,high);rows.append(np.r_[-gradient,0.]);b.append(offset-floor)
    AA,bb=np.asarray(rows),np.asarray(b)
    close(AA,cell['epigraph_A'],'all full-optimum relaxation cuts')
    close(bb,cell['epigraph_b'],'all full-optimum relaxation rhs')
    cert=cell['optimum_lower_certificate'];weights=np.asarray(cert['weights']);potential=cert['potential']
    require(weights.max()<=2e-14,'min LP dual sign')
    require(max(potential+AA[:,:4].T@weights)<=2e-10,'min LP occupancy dual feasibility')
    require(AA[:,4]@weights<=1+2e-12,'min LP epigraph dual feasibility')
    lower=max(0.,float(potential+bb@weights)-GUARD)
    close(lower,cert['bound'],'full optimum lower dual bound')
    close(lower,cell['optimum_lower'],'same full eta-safe optimum lower')
    for record in cell['candidate_cell_scores']:
        close(record['regret_upper']-lower,record['excess_upper'],'final candidate cell excess')


def confidence(counts,halfwidth,lc):
    budget=int(counts[0].sum())
    radius=gamma/abs(amplitude)*np.sqrt(np.log(4/lc['alpha_per_checkpoint'])/(2*budget))
    nhat=(np.asarray([0.,0.,1.,1.])-gamma*counts[:,1]/budget-.1)/amplitude
    s,y=float(v@nhat),float(k@nhat)
    cmin=(np.cos(halfwidth)-np.sin(halfwidth))/np.sqrt(2)
    phi=float(np.arcsin(np.clip(s,np.sin(np.pi/4-halfwidth),np.sin(np.pi/4+halfwidth)))-np.pi/4)
    pr=float(radius/cmin);fi=[max(-halfwidth,phi-pr),min(halfwidth,phi+pr)]
    cs=[(np.cos(p)-np.sin(p))/np.sqrt(2) for p in fi]
    ratios=[(y+offset)/c for offset in [-radius,radius] for c in cs]
    ti=[float(np.arcsin(np.clip(min(ratios),-np.sin(.1),np.sin(.1)))),float(np.arcsin(np.clip(max(ratios),-np.sin(.1),np.sin(.1))))]
    chat=(np.cos(phi)-np.sin(phi))/np.sqrt(2)
    theta=float(np.arcsin(np.clip(y/chat,-np.sin(.1),np.sin(.1))))
    return dict(point_theta=theta,point_phi=phi,theta_interval=ti,phi_interval=fi,
                theta_radius=max(theta-ti[0],ti[1]-theta),phi_radius=pr,
                unit_contrast_radius=float(radius),observed_contrasts=[s,y],alpha=lc['alpha_per_checkpoint'],row_samples=budget)


def audit_case(payload):
    global checks,maxima
    checks=0;maxima={}
    cfg,ci,arm,theta,phi,ref,top_rows=payload
    lc=cfg['learner']
    index_top={(r['case_index'],r['seed'],r['row_budget'],r['method']):r for r in top_rows}
    raw_queries=checkpoint_count=cell_count=candidate_count=output_count=first_stops=coverage_count=0
    stoprows=[]
    ctx=context(theta,phi)
    for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
        stem=f'case_{ci}_seed_{seed}'
        with gzip.open(RUN/'cases'/f'{stem}.json.gz','rt',encoding='utf-8') as stream:stored=json.load(stream)
        with np.load(RUN/'observations'/f'{stem}.npz') as packed:
            valid=int(packed['valid_bits_per_row']);bits=packed['packed_bits'];require(set(packed.files)=={'valid_bits_per_row','packed_bits'},'packed raw inventory')
        require(valid==stored['final_row_budget'] and bits.shape==(4,(valid+7)//8),'actual sampled prefix extent')
        raw=np.unpackbits(bits,axis=1,bitorder='little')[:,:valid]
        P=model(theta,phi).reshape(4,2)
        for row in range(4):
            rng=np.random.default_rng(np.random.SeedSequence([seed,ci,row]))
            expected=(rng.random(valid)<P[row,1]).astype(np.uint8)
            require(np.array_equal(raw[row],expected),'all raw incremental RNG prefix replay')
        raw_queries+=4*valid;require(stored['actual_generated_transitions']==4*valid,'actual query ledger')
        require([cp['row_budget'] for cp in stored['checkpoints']]==cfg['row_budgets'][:len(stored['checkpoints'])],'actual checkpoints are planned prefixes')
        local={(r['row_budget'],r['method']):r for r in stored['rows']};first=None;covered_run=True
        for cp in stored['checkpoints']:
            checkpoint_count+=1;budget=cp['row_budget'];info=cp['info']
            successes=raw[:,:budget].sum(1);counts=np.c_[budget-successes,successes].astype(int)
            require(np.array_equal(counts,cp['observed_counts']),'raw prefix counts')
            ci_expected=confidence(counts,arm['public_phi_prior_halfwidth'],lc)
            for key,value in ci_expected.items():close(value,info['confidence'][key],'two-contrast model confidence '+key)
            require(info['confidence']['finite_sample_joint_model_event'],'finite model event declared')
            ti,fi=ci_expected['theta_interval'],ci_expected['phi_interval']
            covered=bool(ti[0]<=theta<=ti[1] and fi[0]<=phi<=fi[1]);covered_run &= covered
            require(cp['evaluation_only_rectangle_covered']==covered,'rectangle coverage diagnostic')
            grid=np.asarray(info['grid']);angles=np.linspace(np.arcsin(ell),np.arcsin(high),lc['correlation_grid_points'])
            close(grid,np.sin(angles),'angle grid')
            bank,witnesses,anchors=info['bank'],info['V_lower_witnesses'],info['epigraph_anchors']
            require(len(bank)==9 and len(witnesses)==129 and len(anchors)==3,'frozen bank/witness/anchor sizes')
            nominal=context(ci_expected['point_theta'],ci_expected['point_phi'])
            for witness in witnesses:
                mu=independent.occup(nominal['P'],np.asarray(witness['policy']),nominal['rho'],gamma)
                close(mu,witness['occupancy'],'nominal V witness occupancy')
            ts=np.linspace(*ti,lc['theta_cells']+1);ps=np.linspace(*fi,lc['phi_cells']+1)
            require(len(info['cells'])==lc['theta_cells']*lc['phi_cells'],'twelve continuous rectangle cells')
            for j,cell in enumerate(info['cells']):
                tindex,pindex=divmod(j,lc['phi_cells'])
                close(cell['theta_interval'],ts[tindex:tindex+2],'theta partition')
                close(cell['phi_interval'],ps[pindex:pindex+2],'phi partition')
                verify_cell(cell,grid,witnesses,bank,anchors,lc['eta']);cell_count+=1
            require(info['no_exact_critical_optimum_cuts'] and not info['global_nominal_optimizer_claimed'],'off-critical and solver scope')
            for bi,item in enumerate(bank):
                candidate_count+=1;pi=np.asarray(item['policy']);close(pi.sum(1),[1.,1.],'candidate policy stochastic');require(pi.min()>=0,'candidate nonnegative')
                cert=item['certificate'];ends=shared_bound(pi,ti,fi,cert['whole_occupancy_interval'])
                low=min(previous.full_min(mu)[0] for mu in ends)-GUARD
                if item['name']=='reference':low=0.
                gap=max(cell['candidate_cell_scores'][bi]['excess_upper'] for cell in info['cells'])
                close(low,cert['safety_lower'],'whole rectangle safety')
                close(gap,cert['regret_excess_upper'],'whole rectangle excess')
                safe=bool(low>=-lc['eta']);joint=bool(safe and gap<=lc['performance_epsilon'])
                require(cert['safety_certified']==safe and cert['joint_certified']==joint,'correct finite joint candidate flag')
                require(cert['same_full_eta_safe_optimum'],'same full-policy optimum benchmark')
                actual=score(ctx,pi,ref,lc);compare_score(actual,item['evaluation_only_score'])
                if covered:
                    require(low<=actual['actual_worst_utility']+2e-10,'covered model actual safety lower')
                    require(gap>=actual['regret_excess_lower']-2e-10,'covered model actual gap versus population lower')
                    if joint:require(actual['actual_safe'],'no covered false safety certificate')
            selected=min((i for i,item in enumerate(bank) if item['certificate']['safety_certified']),key=lambda i:(bank[i]['certificate']['regret_excess_upper'],i))
            require(selected==info['selected_index'],'valid joint-model certificate selection')
            stop=bool(bank[selected]['certificate']['joint_certified']);require(stop==cp['joint_certificate_stop'],'certificate-only stop')
            if stop and first is None:first=budget
            oldinfo=cp['misspecified_info'];oldbank=oldinfo['bank']
            # Its old theta CI is faithfully reconstructed but never
            # promoted to a valid unknown-phi confidence certificate.
            old_sine=-np.sqrt(160/61)*(k@(counts[:,1]/budget))
            oldpoint=float(np.arcsin(np.clip(old_sine,-np.sin(.1),np.sin(.1))))
            oldrad=float(np.sqrt(160/61)/np.cos(.1)*np.sqrt(np.log(2/lc['alpha_per_checkpoint'])/(2*budget)))
            for key,value in dict(point=oldpoint,radius=oldrad,lower=max(-.1,oldpoint-oldrad),upper=min(.1,oldpoint+oldrad)).items():close(value,oldinfo['confidence'][key],'negative-control orientation CI')
            feasible=[(i,x) for i,x in enumerate(oldbank) if x['certificate']['safety_certified']]
            oldselected=min(feasible,key=lambda t:(t[1]['certificate']['regret_excess_upper'],t[0]))[0]
            require(oldselected==oldinfo['selected_index'],'negative-control policy selection')
            require(oldinfo['negative_control_promise_valid_evaluation_only']==(phi==0.),'misspecified promise flag')
            names=dict(reference='reference',joint_model_max_ray='max_ray',joint_model_half='budget_0.5',joint_model_full='budget_1',joint_model_certified=bank[selected]['name'])
            for method in cfg['methods']:
                row=local[(budget,method)];require(row==index_top[(ci,seed,budget,method)],'case/top output equality')
                if method.startswith('misspecified'):
                    item=next(x for x in oldbank if x['name']=='budget_0.5') if method=='misspecified_half' else oldbank[oldselected]
                    valid_promise=bool(phi==0.)
                else:item=next(x for x in bank if x['name']==names[method]);valid_promise=True
                close(row['policy'],item['policy'],'output bank policy')
                cert=item['certificate'];require(row['selected_candidate_name']==item['name'],'output candidate identity')
                require(row['certificate_model_promise_correct']==valid_promise,'correct structural promise label')
                require(row['claimed_safety_certificate']==cert['safety_certified'] and row['claimed_joint_certificate']==cert['joint_certified'],'output claimed flags')
                require(row['valid_finite_joint_certified']==bool(valid_promise and cert['joint_certified']),'valid versus misspecified joint claim')
                close(row['certificate_safety_lower'],cert['safety_lower'],'output certificate safety lower')
                close(row['certificate_regret_excess_upper'],cert['regret_excess_upper'],'output certificate gap upper')
                require(row['model_rectangle_observed_covered']==covered,'output rectangle coverage')
                compare_score(score(ctx,np.asarray(row['policy']),ref,lc),row);output_count+=1
        expected_final=first if first is not None else max(cfg['row_budgets'])
        require(valid==expected_final,'first valid certificate stopping or declared cap')
        require(stored['stopped_from_valid_joint_certificate']==(first is not None),'terminal stop flag')
        first_stops+=first is not None;coverage_count+=covered_run
        stoprows.append(dict(case_index=ci,arm=arm['name'],theta=theta,phi=phi,seed=seed,final_row_budget=valid,first_valid_joint_stop=first is not None,all_observed_rectangles_covered=covered_run))
    print(json.dumps({'cases':ci+1,'checkpoints':checkpoint_count,'cells':cell_count,'checks':checks,'worker_case_completed':True}),flush=True)
    return dict(raw_queries=raw_queries,checkpoints=checkpoint_count,cells=cell_count,candidates=candidate_count,
                outputs=output_count,first_stops=first_stops,coverage=coverage_count,stops=stoprows,
                checks=checks,auxiliary_checks=previous.checks,maxima=maxima)


def main():
    global checks,maxima
    started=time.perf_counter();cfg=read(HERE/'protocol_calibration_learning.json');lc=cfg['learner']
    result=read(RUN/'results.json');status=read(RUN/'status.json');prov=read(RUN/'provenance.json')
    require(result['status']==status['status']=='completed','completed run')
    require(status['completed']==status['total']==48,'completed runs')
    require(result['protocol']==cfg,'protocol identity')
    require(result['source_sha256']==prov['source_sha256_before_first_draw'],'source before/after hashes')
    for name,digest in result['source_sha256'].items():require(sha(HERE/name)==digest,'source immutable '+name)
    require(len(result['source_sha256'])==11,'eleven frozen sources')
    require(sha(HERE/'population_preflight.json')==prov['population_preflight_sha256'],'before-draw population preflight unchanged')
    manifest=read(RUN/'artifact_manifest.json')['sha256']
    inventory={p.relative_to(RUN).as_posix() for p in RUN.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'}
    require(set(manifest)==inventory,'complete raw/case artifact inventory')
    for name,digest in manifest.items():require(sha(RUN/name)==digest,'artifact immutable '+name)
    old=[]
    for directory in [PRIOR,HERE.parent/'adaptive_safety_validation_2026-10-14',HERE.parent/'nearcritical_validation_2026-10-14']:
        mm=read(directory/'artifact_manifest.json')['sha256'];old.append((directory,mm))
        require(all(sha(directory/name)==digest for name,digest in mm.items()),'old stage immutable')
    require(lc['alpha_per_checkpoint']*len(cfg['row_budgets'])<=.05+1e-14,'four planned checkpoint alpha allocation')
    source=(HERE/'run_calibration_learning.py').read_text(encoding='utf-8')
    require(source.index("stop=bool(selected['certificate']['joint_certified'])")<source.index('truth=score('),'true-score excluded from stopping')
    require(read(HERE/'calibration_interval_helpers_selftest.json')['status']=='passed','separate analytic-helper preflight')
    refs=read(RUN/'population_comparator_enclosures.json');pop_count=0
    for key,ref in refs.items():
        theta,phi=map(float,key.split(':'));ctx=context(theta,phi)
        close(ctx['q'],q,'fixed reference q public class')
        close(ctx['s'],(np.cos(phi)+np.sin(phi))/np.sqrt(2),'normal critical formula theta-independent')
        copied=dict(ref,case=key);popcfg=dict(ell=ell,high=high,eta=lc['eta'],evaluation_grid_points=129)
        independent.audit_comparator(ctx,copied,popcfg);pop_count+=1
    index_top={(r['case_index'],r['seed'],r['row_budget'],r['method']):r for r in result['rows']}
    require(len(index_top)==len(result['rows']),'top output key uniqueness')
    cases=[(a,t,p) for a in cfg['arms'] for t in cfg['private_thetas_sampling_evaluation_only'] for p in a['private_phis_sampling_evaluation_only']]
    raw_queries=checkpoint_count=cell_count=candidate_count=output_count=first_stops=coverage_count=0
    stoprows=[]
    payloads=[(cfg,ci,arm,theta,phi,refs[f'{theta}:{phi}'],
               [r for r in result['rows'] if r['case_index']==ci])
              for ci,(arm,theta,phi) in enumerate(cases)]
    with concurrent.futures.ProcessPoolExecutor(max_workers=8) as pool:
        for part in pool.map(audit_case,payloads):
            raw_queries+=part['raw_queries'];checkpoint_count+=part['checkpoints'];cell_count+=part['cells']
            candidate_count+=part['candidates'];output_count+=part['outputs'];first_stops+=part['first_stops']
            coverage_count+=part['coverage'];stoprows.extend(part['stops'])
            checks+=part['checks'];previous.checks+=part['auxiliary_checks']
            for name,value in part['maxima'].items():maxima[name]=max(maxima.get(name,0.),value)
    require(raw_queries==result['actual_unique_transitions'],'actual sampled/stopped query total')
    require(result['full_maximum_budget_counterfactual_transitions']==4*max(cfg['row_budgets'])*48,'counterfactual allocation distinct')
    require(output_count==len(result['rows']),'all output policies checked')
    budgets={(s['case_index'],s['seed']):s['final_row_budget'] for s in stoprows}
    finalrows=[r for r in result['rows'] if r['row_budget']==budgets[r['case_index'],r['seed']]]
    require(finalrows==result['final_rows'],'final rows at actual stopping')
    for group in result['final_groups']:
        rr=[r for r in finalrows if r['arm']==group['arm'] and r['method']==group['method']]
        expected=dict(runs=len(rr),actual_safe=sum(r['actual_safe'] for r in rr),valid_finite_joint_certified=sum(r['valid_finite_joint_certified'] for r in rr),claimed_joint_certificates=sum(r['claimed_joint_certificate'] for r in rr),false_claim_safety_failures=sum(r['claimed_joint_certificate'] and not r['actual_safe'] for r in rr),population_joint_sufficient_success=sum(r['population_joint_sufficient_success'] for r in rr),definite_performance_failure=sum(r['definite_performance_failure'] for r in rr))
        for key,value in expected.items():require(group[key]==value,'final group '+key)
    require(all(sha(HERE/name)==digest for name,digest in result['source_sha256'].items()),'sources unchanged after audit')
    require(all(sha(RUN/name)==digest for name,digest in manifest.items()),'run unchanged after audit')
    for directory,mm in old:require(all(sha(directory/name)==digest for name,digest in mm.items()),'past frozen stage unchanged')
    output=dict(status='passed',audit_source_sha256=sha(__file__),root_core_runner_not_imported=True,
        shared_analytic_interval_helper_source_sha256=sha(HERE/'calibration_interval_helpers.py'),
        interval_helper_is_shared_not_claimed_as_second_independent_algorithm=True,
        independent_structured_auditor_source_sha256=sha(PRIOR/'audit_structured_learning.py'),
        recorded_checks=checks+independent.checks+previous.checks,local_checks=checks,parallel_case_workers=8,
        actual_generated_observations_fully_RNG_replayed=raw_queries,case_seed_runs=48,
        observed_all_rectangle_coverage_runs=coverage_count,first_valid_joint_stops=first_stops,
        checkpoints=checkpoint_count,continuous_model_cells=cell_count,candidate_certificates=candidate_count,actual_output_policy_rows=output_count,
        population_comparator_cases_independently_recertified=pop_count,
        full_eta_safe_optimum_upper_witness_and_lower_duals_checked=True,
        incorrect_exact_critical_optimality_cuts_not_used=True,
        negative_control_promise_flags_and_policy_selection_checked=True,
        negative_control_all_old_LP_duals_not_reaudited=True,
        optimizer_trajectories_not_bitwise_regenerated=True,additional_environment_queries=0,
        statistical_scope_nonasymptotic_model_event_only_under_correct_family=True,
        not_joint95percent_over_all48runs=True,numerical_float64_not_formal_directed_rounding=True,
        source_sha256=result['source_sha256'],manifest_entries=len(manifest),maximum_absolute_errors=maxima,
        actual_stops=stoprows,final_groups=result['final_groups'],elapsed_seconds=time.perf_counter()-started,
        limitations=['The analytic rectangle helper is shared with the learner; its deterministic inequalities were separately reviewed/preflighted and re-evaluated, not claimed as a second independently implemented interval algorithm.',
                     'Old negative-control LP internals were not all reaudited. Their orientation CI, selection, policy identity, false-promise flags and actual deployment were checked; old theorem cannot be exported to phi!=0.',
                     'All-data baselines share acquired prefixes; their own first stopping times were not separately measured.',
                     'Budget-cap noncertification is not impossibility or actual performance failure.',
                     'Model coverage is finite-sample under the declared family. Numerical envelopes use float64 guards, not formal directed rounding; optimizer trajectories were not regenerated.'])
    (HERE/'audit_calibration_learning.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:v for k,v in output.items() if k not in ['actual_stops','limitations']},ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
