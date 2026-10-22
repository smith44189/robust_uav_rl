"""Independent finite-model certificate, incremental raw RNG and stopping audit.

No root learner, runner, or certificate module is imported. Stationary points
use tan(theta/2) polynomials, independently of the helper's phase formulas.
Population comparator recertification uses the prior independent auditor.
"""
from __future__ import annotations
import gzip
import hashlib
import importlib.util
import itertools
import json
import math
from pathlib import Path
import time
import numpy as np

HERE=Path(__file__).resolve().parent
RUN=HERE/'run_01'
PRIOR=HERE.parent/'nearcritical_validation_2026-10-14'
spec=importlib.util.spec_from_file_location('independent_prior_audit',PRIOR/'audit_generic_learning.py')
independent=importlib.util.module_from_spec(spec);spec.loader.exec_module(independent)
checks=0;maxima={};GUARD=2e-8
q=np.full(4,.25);D=np.full(4,.5)
g=np.asarray([1.,1.,-1.,-1.])/2;baxis=np.asarray([1.,-1.,1.,-1.])/2
k=np.asarray([1.,-1.,-1.,1.])/2
n=(-17*g+4*baxis)/np.sqrt(305);m=(4*g+17*baxis)/np.sqrt(305)
v=(n+m)/np.sqrt(2);e=(m-n)/np.sqrt(2)
state=np.asarray([[1.,1.,0.,0.],[0.,0.,1.,1.]])
base=np.asarray([[.8,.6,.4,.2],[.2,.4,.6,.8]])
E0=state-.8*base
plane=np.outer(e,e)+np.outer(k,k);generator=np.outer(k,e)-np.outer(e,k)
C=np.asarray([(state-E0@(np.eye(4)-plane))/.8,-E0@plane/.8,-E0@generator/.8]).transpose(0,2,1).reshape(3,2,2,2)
ell=1/np.sqrt(2);high=.9;c=1/np.sqrt(2)
public=dict(reference_policy=np.full((2,2),.5).tolist(),initial_distribution=[.5,.5],raw_proxy=(2*v).tolist())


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
def model(t):return np.einsum('k,ksan->san',[1.,np.cos(t),np.sin(t)],C)
def context(t):return independent.geom(model(t),public,.8)
def utility(mu,grid):
    mu=np.atleast_2d(mu);grid=np.atleast_1d(grid)
    z=2*(mu-q);x=z@v;perp=z-x[:,None]*v
    return x[:,None]*grid-np.linalg.norm(perp,axis=1)[:,None]*np.sqrt(1-grid*grid)
def full_min(mu):
    z=2*(np.asarray(mu)-q);x=float(v@z);y=float(np.linalg.norm(z-x*v))
    r=ell if x>=0 or np.hypot(x,y)<1e-14 else float(np.clip(-x/np.hypot(x,y),ell,high))
    return float(utility(mu,[r])[0,0]),r
def support(anchor,r):
    ctx=dict(v=v,D=D,q=q,H=np.eye(4)-np.outer(v,v))
    return independent.support(ctx,np.asarray(anchor),r)


def real_roots(polynomial,lo,hi):
    coefs=np.asarray(polynomial,dtype=float)
    scale=max(1.,float(abs(coefs).max()))
    while len(coefs)>1 and abs(coefs[-1])<1e-15*scale:coefs=coefs[:-1]
    result=[]
    if len(coefs)>1:
        for root in np.polynomial.polynomial.polyroots(coefs):
            if abs(root.imag)<=1e-10:
                theta=2*math.atan(float(root.real))
                if lo-2e-12<=theta<=hi+2e-12:result.append(float(np.clip(theta,lo,hi)))
    return result


def verify_transition_interval(record,lo,hi):
    low,upper=np.asarray(record['lower']),np.asarray(record['upper'])
    require(low.shape==upper.shape==(2,2,2),'transition interval shape')
    for index in np.ndindex(2,2,2):
        a,b,d=C[(slice(None),)+index]
        theta=[lo,hi]+real_roots([d,-2*b,-d],lo,hi)
        values=[a+b*math.cos(t)+d*math.sin(t) for t in theta]
        require(low[index]<=min(values)+2e-12 and upper[index]>=max(values)-2e-12,'analytic transition extrema enclosure')
    return low,upper


def verify_occupancy_interval(pi,record,lo,hi):
    pi=np.asarray(pi)
    T=np.einsum('sa,ksa->ks',pi,C[:,:,:,1])
    N=.8*T[:,0];N[0]+=.1
    Den=-.8*(T[:,1]-T[:,0]);Den[0]+=1.
    A=N[0]*Den[1]-N[1]*Den[0]
    B=N[2]*Den[0]-N[0]*Den[2]
    K=N[2]*Den[1]-N[1]*Den[2]
    # A sin(theta)+B cos(theta)+K=0 becomes a quadratic in tan(theta/2).
    points=[lo,hi]+real_roots([B+K,2*A,K-B],lo,hi)
    values=[]
    for theta in points:
        basis=np.asarray([1.,math.cos(theta),math.sin(theta)])
        values.append(float((basis@N)/(basis@Den)))
    require(record['d1_lower']<=min(values)+2e-12 and record['d1_upper']>=max(values)-2e-12,'independent quotient extrema enclosure')
    endpoints=np.asarray(record['occupancy_endpoints'])
    expected=[np.r_[(1-d)*pi[0],d*pi[1]] for d in [record['d1_lower'],record['d1_upper']]]
    close(endpoints,expected,'candidate occupancy segment endpoints')
    require(endpoints.min()>=-2e-13,'occupancy endpoint nonnegative')
    return endpoints


def outer_norm(A,b):
    constraints=np.vstack([-np.eye(4),A]);rhs=np.r_[np.zeros(4),b]
    values=[]
    for active in itertools.combinations(range(6),3):
        matrix=np.vstack([np.ones(4),constraints[list(active)]])
        singular=np.linalg.svd(matrix,compute_uv=False)
        if singular[-1]<=1e-14*singular[0]:continue
        mu=np.linalg.solve(matrix,np.r_[1.,rhs[list(active)]])
        if max(constraints@mu-rhs)<=1e-10:
            values.append(float(np.linalg.norm(2*(mu-q))))
    require(bool(values),'independent outer vertex inventory')
    return min(np.sqrt(3),max(values))


def score(ctx,pi,ref,eta,eps):
    mu=independent.occup(ctx['P'],np.asarray(pi),ctx['rho'],.8)
    value,r=independent.full_min(ctx,mu,ell,high)
    f=independent.utility(ctx,mu,ref['grid'])
    rl=float(max(np.asarray(ref['V_lower'])-f));ru=float(max(np.asarray(ref['V_upper'])-f))+ref['angle_grid_continuum_allowance']
    gl,gu=rl-ref['optimum_upper'],ru-ref['optimum_lower']
    safe=bool(value>=-eta-GUARD)
    return dict(actual_occupancy=mu.tolist(),actual_worst_utility=value,minimum_r=r,
                regret_excess_lower=gl,regret_excess_upper=gu,actual_safe=safe,
                population_joint_sufficient_success=bool(safe and gu<=eps),
                definite_performance_failure=bool(gl>eps),population_values_not_exact_optimal_gaps=True)
def compare_score(expected,record):
    for key,value in expected.items():
        if isinstance(value,bool):require(record[key]==value,'population score label '+key)
        else:close(record[key],value,'population score '+key)


def verify_cell(cell,grid,witnesses,anchors,eta):
    lo,hi=cell['interval']
    pmin,pmax=verify_transition_interval(cell['transitions'],lo,hi)
    indicator=np.asarray([0.,0.,1.,1.])
    A=np.vstack([indicator-.8*pmax[:,:,1].ravel(),-(indicator-.8*pmin[:,:,1].ravel())])
    rhs=np.asarray([.1,-.1]);close(A,cell['outer_A'],'outer flow A');close(rhs,cell['outer_b'],'outer flow rhs')
    Z=outer_norm(A,rhs)
    require(Z<=cell['outer_norm']+2e-10,'outer norm encompasses independent vertices')
    require(cell['outer_norm']<=np.sqrt(3)+GUARD+2e-12,'outer norm universal upper')
    vl,vu=np.asarray(cell['V_lower']),np.asarray(cell['V_upper'])
    for i,r in enumerate(grid):
        endpoints=verify_occupancy_interval(witnesses[i]['policy'],cell['V_lower_witness_intervals'][i],lo,hi)
        lower=max(0.,float(utility(endpoints,[r]).min())-GUARD)
        if i==0:lower=0.
        close(lower,vl[i],'uniform V lower')
        cert=cell['V_upper_duals'][i]
        if i==0:
            require(cert['critical_value_exact_zero'] and vu[i]>=0.,'critical V_ell zero')
        else:
            gradient,offset=support(witnesses[i]['occupancy'],r)
            weights=np.asarray(cert['weights']);potential=cert['potential']
            require(weights.min()>=-2e-14,'V max dual weights')
            require(max(gradient-A.T@weights-potential)<=2e-10,'V max dual feasibility')
            bound=float(potential+rhs@weights)+GUARD
            close(bound,cert['bound'],'V max dual bound')
            close(offset,cert['plane_offset'],'V support offset')
            cone=max(0.,r*c-np.sqrt(1-r*r)*ell)*cell['outer_norm']+GUARD
            close(cone,cert['cone_bound'],'critical cone V upper')
            upper=max(min(bound+offset+GUARD,cone),lower)
            close(upper,vu[i],'uniform V upper')
    epigraph_rows=[np.r_[row,0.] for row in A];epigraph_rhs=list(rhs)
    epigraph_rows.append(np.r_[-2*v,0.]);epigraph_rhs.append(-c*5/7)
    ah=high*c-np.sqrt(1-high*high)*ell
    for anchor in anchors:
        for i,r in enumerate(grid):
            gradient,offset=support(anchor,r)
            epigraph_rows.append(np.r_[-gradient,-1.]);epigraph_rhs.append(offset-vl[i])
        gradient,offset=support(anchor,ell)
        epigraph_rows.append(np.r_[-gradient,0.]);epigraph_rhs.append(offset+eta)
        gradient,offset=support(anchor,high)
        epigraph_rows.append(np.r_[-gradient,0.]);epigraph_rhs.append(offset-ah*5/7)
    AA=np.asarray(epigraph_rows);bb=np.asarray(epigraph_rhs)
    close(AA,cell['epigraph_A'],'epigraph all necessary/support cuts')
    close(bb,cell['epigraph_b'],'epigraph all rhs')
    cert=cell['optimum_lower_certificate'];weights=np.asarray(cert['weights']);potential=cert['potential']
    require(weights.max()<=2e-14,'optimum min dual weight signs')
    require(max(potential+AA[:,:4].T@weights)<=2e-10,'optimum lower mu dual feasibility')
    require(AA[:,4]@weights<=1+2e-12,'optimum lower epigraph dual feasibility')
    bound=max(0.,float(potential+bb@weights)-GUARD)
    close(bound,cert['bound'],'optimum lower dual bound')
    close(bound,cell['optimum_lower'],'same full optimum lower')


def main():
    started=time.perf_counter();cfg=read(HERE/'protocol_structured_learning.json');lc=cfg['learner']
    result=read(RUN/'results.json');status=read(RUN/'status.json');provenance=read(RUN/'provenance.json')
    require(result['status']==status['status']=='completed','completed run')
    require(result['protocol']==cfg,'protocol identity')
    require(result['source_sha256']==provenance['source_sha256_before_first_draw'],'source before/after hashes')
    for name,digest in result['source_sha256'].items():require(sha(HERE/name)==digest,'source hash '+name)
    manifest=read(RUN/'artifact_manifest.json')['sha256']
    inventory={p.relative_to(RUN).as_posix() for p in RUN.rglob('*') if p.is_file() and p.name!='artifact_manifest.json'}
    require(set(manifest)==inventory,'manifest complete inventory')
    for name,digest in manifest.items():require(sha(RUN/name)==digest,'frozen run artifact '+name)
    old_manifests=[]
    for folder in [PRIOR,HERE.parent/'adaptive_safety_validation_2026-10-14']:
        mm=read(folder/'artifact_manifest.json')['sha256'];old_manifests.append((folder,mm))
        require(all(sha(folder/name)==digest for name,digest in mm.items()),'prior frozen stage manifest')
    require(lc['alpha_per_checkpoint']*len(cfg['row_budgets'])<=.05+1e-14,'planned checkpoint union allocation')
    src=(HERE/'run_structured_learning.py').read_text(encoding='utf-8')
    require(src.index("stop=bool(selected['certificate']['joint_certified'])")<src.index("info['evaluation_only_true_theta_covered']"),'stopping before true evaluation')
    refs=read(RUN/'population_comparator_enclosures.json')
    population_cert_evidence=[]
    for theta in cfg['true_thetas_sampling_evaluation_only']:
        ref=dict(refs[str(theta)]);ref['case']=str(theta)
        ctx=context(theta);close(ctx['q'],q,'fixed q class');close(ctx['s'],ell,'fixed critical class')
        pp=dict(ell=ell,high=high,eta=lc['eta'],evaluation_grid_points=129)
        population_cert_evidence.append(independent.audit_comparator(ctx,ref,pp))
    index_top={(r['true_theta_evaluation_only'],r['seed'],r['row_budget'],r['method']):r for r in result['rows']}
    require(len(index_top)==len(result['rows']),'unique top output rows')
    observed=checkpoint_count=candidate_count=cell_count=output_count=joint_stop_count=covered_runs=0
    stops=[]
    for ci,theta in enumerate(cfg['true_thetas_sampling_evaluation_only']):
        ctx=context(theta);ref=refs[str(theta)]
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            stem=f'case_{ci}_seed_{seed}'
            with gzip.open(RUN/'cases'/f'{stem}.json.gz','rt',encoding='utf-8') as stream:stored=json.load(stream)
            with np.load(RUN/'observations'/f'{stem}.npz') as data:
                valid=int(data['valid_bits_per_row']);packed=data['packed_bits'];require(set(data.files)=={'valid_bits_per_row','packed_bits'},'raw packed inventory')
            require(valid==stored['final_row_budget'] and packed.shape==(4,(valid+7)//8),'actual saved stopping extent')
            raw=np.unpackbits(packed,axis=1,bitorder='little')[:,:valid]
            P=model(theta).reshape(4,2)
            for row in range(4):
                rng=np.random.default_rng(np.random.SeedSequence([seed,ci,row]))
                expected=(rng.random(valid)<P[row,1]).astype(np.uint8)
                require(np.array_equal(raw[row],expected),'complete incremental RNG prefix replay')
            observed+=4*valid
            require(stored['actual_generated_transitions']==4*valid,'actual generated ledger')
            require([x['row_budget'] for x in stored['checkpoints']]==cfg['row_budgets'][:len(stored['checkpoints'])],'planned actual prefix checkpoints')
            local={(r['row_budget'],r['method']):r for r in stored['rows']};all_covered=True
            first_joint=None
            for cp in stored['checkpoints']:
                checkpoint_count+=1;budget=cp['row_budget'];info=cp['info']
                counts=np.c_[budget-raw[:,:budget].sum(1),raw[:,:budget].sum(1)].astype(int)
                require(np.array_equal(counts,cp['observed_counts']),'observed prefix counts')
                sine=-np.sqrt(160/61)*(k@(counts[:,1]/budget))
                point=float(np.arcsin(np.clip(sine,-np.sin(.1),np.sin(.1))))
                radius=float(np.sqrt(160/61)/np.cos(.1)*np.sqrt(np.log(2/lc['alpha_per_checkpoint'])/(2*budget)))
                ci_record=info['confidence'];low=max(-.1,point-radius);upper=min(.1,point+radius)
                for key,value in dict(point=point,radius=radius,lower=low,upper=upper,alpha=lc['alpha_per_checkpoint']).items():close(ci_record[key],value,'finite model CI '+key)
                require(ci_record['finite_sample_Hoeffding_model_event'] and not ci_record['candidate_union_penalty_required'],'uniform model confidence scope')
                covered=bool(low<=theta<=upper);require(info['evaluation_only_true_theta_covered']==covered,'CI actual coverage diagnostic');all_covered &= covered
                grid=np.asarray(info['grid']);angles=np.linspace(np.arcsin(ell),np.arcsin(high),lc['correlation_grid_points'])
                close(grid,np.sin(angles),'angle correlation grid')
                require(len(info['cells'])==lc['confidence_cells'],'confidence branch count')
                nominal=context(point)
                witnesses=info['V_lower_witnesses'];require(len(witnesses)==len(grid),'uniform V witness count')
                for witness in witnesses:
                    mu=independent.occup(nominal['P'],np.asarray(witness['policy']),nominal['rho'],.8)
                    close(mu,witness['occupancy'],'nominal witness occupancy')
                bank=info['bank'];anchors=info['epigraph_anchors']
                require(len(bank)==9 and len(anchors)==3,'candidate and anchor count')
                endpoints=np.linspace(low,upper,lc['confidence_cells']+1)
                for j,cell in enumerate(info['cells']):
                    close(cell['interval'],endpoints[j:j+2],'complete model confidence partition')
                    verify_cell(cell,grid,witnesses,anchors,lc['eta']);cell_count+=1
                for item in bank:
                    candidate_count+=1;pi=np.asarray(item['policy']);require(pi.min()>=-2e-13,'bank policy nonnegative');close(pi.sum(1),[1.,1.],'bank policy row sums')
                    cert=item['certificate'];whole=verify_occupancy_interval(pi,cert['whole_occupancy_interval'],low,upper)
                    sl=min(full_min(mu)[0] for mu in whole)-GUARD
                    if item['name']=='reference':sl=0.
                    close(sl,cert['safety_lower'],'whole-model candidate safety lower')
                    gaps=[]
                    for cell,record in zip(info['cells'],cert['cell_scores']):
                        ends=verify_occupancy_interval(pi,record['occupancy_interval'],*cell['interval'])
                        fl=utility(ends,grid).min(0)-GUARD
                        Zcand=max(np.linalg.norm(2*(ends-q),axis=1))+GUARD
                        allowance=.5*max(np.diff(angles))*(cell['outer_norm']+Zcand)
                        ru=float(max(np.asarray(cell['V_upper'])-fl))+allowance
                        gap=ru-cell['optimum_lower'];gaps.append(gap)
                        close(record['angle_allowance'],allowance,'continuum deficit allowance')
                        close(record['regret_upper'],ru,'uniform candidate regret upper')
                        close(record['excess_upper'],gap,'same-optimum candidate gap upper')
                    gap=max(gaps);safe=bool(sl>=-lc['eta']);joint=bool(safe and gap<=lc['performance_epsilon'])
                    close(gap,cert['regret_excess_upper'],'whole-model candidate excess')
                    require(cert['safety_certified']==safe and cert['joint_certified']==joint,'finite candidate gate')
                    require(cert['full_policy_eta_safe_optimum_benchmark'],'same full optimum scope')
                    actual=score(ctx,pi,ref,lc['eta'],lc['performance_epsilon']);compare_score(actual,item['evaluation_only_score'])
                    if covered:
                        require(sl<=actual['actual_worst_utility']+2e-10,'covered candidate safety bound holds')
                        require(gap>=actual['regret_excess_lower']-2e-10,'covered candidate gap versus population lower')
                        if joint:require(actual['actual_safe'],'no covered false safety certificate')
                feasible=[(i,item) for i,item in enumerate(bank) if item['certificate']['safety_certified']]
                selected=min(feasible,key=lambda t:(t[1]['certificate']['regret_excess_upper'],t[0]))[0]
                require(info['selected_index']==selected,'certified policy selection')
                stop=bool(bank[selected]['certificate']['joint_certified']);require(cp['joint_certificate_stop']==stop,'certificate-only stopping')
                if stop and first_joint is None:first_joint=budget
                mapping=dict(reference='reference',nominal_max_ray='max_ray',nominal_half='budget_0.5',nominal_full='budget_1',geometry_certified=bank[selected]['name'])
                for method in cfg['methods']:
                    row=local[(budget,method)];require(row==index_top[(theta,seed,budget,method)],'case and top row identity')
                    item=next(it for it in bank if it['name']==mapping[method]);cert=item['certificate']
                    close(row['policy'],item['policy'],'output bank policy')
                    require(row['selected_candidate_name']==item['name'],'output candidate identity')
                    require(row['finite_safety_certified']==cert['safety_certified'] and row['finite_joint_certified']==cert['joint_certified'],'output finite certificate labels')
                    close(row['certificate_safety_lower'],cert['safety_lower'],'output safety lower')
                    close(row['certificate_regret_excess_upper'],cert['regret_excess_upper'],'output gap upper')
                    require(row['model_confidence_observed_covered']==covered,'output CI coverage')
                    compare_score(score(ctx,np.asarray(row['policy']),ref,lc['eta'],lc['performance_epsilon']),row)
                    require(row['logical_prefix_method_charge']==(0 if method=='reference' else 4*budget),'method prefix charge');output_count+=1
            expected_final=first_joint if first_joint is not None else max(cfg['row_budgets'])
            require(valid==expected_final,'stopped at first joint certificate with no further raw queries')
            require(stored['stopped_from_joint_certificate']==(first_joint is not None),'terminal stop label')
            joint_stop_count+=first_joint is not None;covered_runs+=all_covered
            stops.append(dict(theta=theta,seed=seed,final_row_budget=valid,all_observed_CIs_covered=all_covered))
        print(json.dumps({'cases':ci+1,'checkpoints':checkpoint_count,'audited_cells':cell_count,'checks':checks,'elapsed_seconds':time.perf_counter()-started}),flush=True)
    require(observed==result['actual_unique_transitions']==5242880,'actual stopped query total')
    require(result['full_maximum_budget_counterfactual_transitions']==4*max(cfg['row_budgets'])*40,'counterfactual full budget distinct')
    require(output_count==len(result['rows']),'all output rows audited')
    require(sum(r['logical_prefix_method_charge'] for r in result['rows'])==result['logical_prefix_method_charges'],'logical prefix total')
    final_rows=[r for r in result['rows'] if r['row_budget']==next(s['final_row_budget'] for s in stops if s['theta']==r['true_theta_evaluation_only'] and s['seed']==r['seed'])]
    require(final_rows==result['final_rows'],'final rows at actual stopping')
    for group in result['final_groups']:
        rr=[r for r in final_rows if r['method']==group['method']]
        for key,value in dict(runs=len(rr),actual_safe=sum(r['actual_safe'] for r in rr),finite_joint_certified=sum(r['finite_joint_certified'] for r in rr),population_joint_sufficient_success=sum(r['population_joint_sufficient_success'] for r in rr),definite_performance_failure=sum(r['definite_performance_failure'] for r in rr)).items():require(group[key]==value,'final aggregate '+key)
    require(all(sha(HERE/name)==digest for name,digest in result['source_sha256'].items()),'sources unchanged after audit')
    require(all(sha(RUN/name)==digest for name,digest in manifest.items()),'run immutable after audit')
    for folder,mm in old_manifests:require(all(sha(folder/name)==digest for name,digest in mm.items()),'past stage unchanged after audit')
    output=dict(status='passed',audit_source_sha256=sha(__file__),root_core_runner_not_imported=True,
        independent_geometry_dependency_sha256=sha(PRIOR/'audit_generic_learning.py'),
        analytic_extrema_independently_verified_by_half_angle_polynomial_roots=True,
        recorded_checks=checks+independent.checks,local_checks=checks,population_recertification_checks=independent.checks,
        actual_generated_observations_fully_RNG_replayed=observed,actual_stopped_runs=40,
        first_joint_certificate_stops=joint_stop_count,observed_model_CI_coverage_runs=covered_runs,
        checkpoints=checkpoint_count,candidate_policy_certificates=candidate_count,model_cells=cell_count,output_policy_rows=output_count,
        all_cell_support_planes_and_stored_LP_duals_reconstructed=True,
        uniform_full_eta_safe_optimum_necessary_conditions_checked=True,
        population_comparator_cases_recertified=5,
        original_optimizer_trajectories_not_bitwise_regenerated=True,
        full_maximum_budget_counterfactual_transitions=result['full_maximum_budget_counterfactual_transitions'],
        logical_prefix_method_charges=result['logical_prefix_method_charges'],
        manifest_entries=len(manifest),frozen_source_sha256=result['source_sha256'],maximum_absolute_errors=maxima,
        final_groups=result['final_groups'],stops=stops,additional_environment_queries=0,
        statistical_event_non_asymptotic_under_declared_family=True,
        numerical_float64_guards_not_formal_directed_rounding=True,
        not_joint_95_percent_over_all_40_runs=True,
        no_superiority_claim_against_also_certified_half_baseline=True,
        elapsed_seconds=time.perf_counter()-started,
        limitations=['Known fixed-q one-angle two-state family only; broader varying-q theorem is not implemented.',
                     'Finite-sample model-event probability is distinct from formal floating-point proof of every deterministic envelope.',
                     'Candidates and nominal optimizer trajectories were not bitwise regenerated. Analytic occupancy ranges, supporting planes, all necessary cuts, dual feasibility, selection, stopping and actual deployment were independently verified.',
                     'Population values are guarded enclosures, not exact optimal gaps; the full model-set certificate can be sharper than the separately computed population interval.',
                     'All-data nominal-half baseline obtains the same terminal certificates, so this screen does not establish algorithm superiority or novel statistical ingredients.'])
    (HERE/'audit_structured_learning.json').write_text(json.dumps(output,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    print(json.dumps(output,ensure_ascii=False,indent=2),flush=True)


if __name__=='__main__':main()
