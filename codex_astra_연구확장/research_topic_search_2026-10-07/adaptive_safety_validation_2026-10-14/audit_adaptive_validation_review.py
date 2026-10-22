"""Independent cross-review after discovering a completed prior audit.
No learner, runner, prior auditor or optimizer is imported. Existing files immutable.
"""
from pathlib import Path
import hashlib, json, time
import numpy as np
from scipy.stats import norm

HERE=Path(__file__).resolve().parent
RUN=HERE/'run_01'
checks=0
errors={}
def read(p):
    return json.loads(Path(p).read_text(encoding='utf-8'))
def digest(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def need(test,label):
    global checks
    checks+=1
    if not bool(test): raise AssertionError(label)
def close(x,y,label,tol=3e-10):
    err=float(np.max(np.abs(np.asarray(x)-np.asarray(y))))
    errors[label]=max(errors.get(label,0.),err)
    need(err<=tol,f'{label}: {err}')
def occupancy(P,pi,rho,gamma):
    T=np.sum(P*pi[:,:,None],axis=1)
    d=np.linalg.solve(np.eye(len(rho))-gamma*T.T,(1-gamma)*rho)
    return (d[:,None]*pi).ravel()
def quantities(P,pi,ref,raw,rho,gamma,ell,high):
    mu=occupancy(P,pi,rho,gamma)
    q=occupancy(P,ref,rho,gamma)
    mean=q@raw
    sigma=np.sqrt(q@((raw-mean)**2))
    w=(raw-mean)/sigma
    delta=mu-q
    x=float(delta@w)
    chi=float((delta*delta/q).sum())
    y=float(np.sqrt(max(0.,chi-x*x)))
    choices=[ell,high]
    if x<0 and x*x+y*y>0:
        interior=-x/np.sqrt(x*x+y*y)
        if ell<=interior<=high: choices.append(interior)
    val,r=min((r*x-np.sqrt(1-r*r)*y,r) for r in choices)
    return dict(mu=mu,q=q,w=w,sigma=sigma,x=x,y=y,val=val,r=r)
def differential_tangents(P,pi,ref,raw,rho,gamma,ell,high):
    k=quantities(P,pi,ref,raw,rho,gamma,ell,high)
    S,A,_=P.shape
    Rmu=np.linalg.inv(np.eye(S)-gamma*np.sum(P*pi[:,:,None],axis=1).T)
    Rq=np.linalg.inv(np.eye(S)-gamma*np.sum(P*ref[:,:,None],axis=1).T)
    out=np.zeros((S*A,S))
    d=k['mu']-k['q']
    center=raw-k['q']@raw
    for row in range(S*A):
        for j in range(S-1):
            direction=np.zeros(S); direction[j]=1.; direction[-1]=-1.
            dmu=(gamma*k['mu'][row]*(Rmu@direction)[:,None]*pi).ravel()
            dq=(gamma*k['q'][row]*(Rq@direction)[:,None]*ref).ravel()
            dvar=float(dq@(center*center))
            dw=-(dq@raw)/k['sigma']-k['w']*dvar/(2*k['sigma']**2)
            dx=float((dmu-dq)@k['w']+d@dw)
            dchi=float((2*d/k['q'])@(dmu-dq)-(d*d/(k['q']**2))@dq)
            dy=(dchi-2*k['x']*dx)/(2*k['y'])
            out[row,j]=k['r']*dx-np.sqrt(1-k['r']**2)*dy
    return k,out
def main():
    started=time.perf_counter()
    cfg=read(HERE/'protocol_adaptive_validation.json')
    results=read(RUN/'results.json')
    prior_audit=read(HERE/'audit_adaptive_validation.json')
    fixture=read(HERE/cfg['models_source'])
    refs=read(HERE/cfg['evaluation_source'])
    publics={x['name']:x for x in fixture['contexts']}
    preserved=[HERE/'audit_adaptive_validation.py',HERE/'audit_adaptive_validation.json']
    preserved_before={str(p):digest(p) for p in preserved}
    need(prior_audit['status']=='passed','existing audit passed')
    need(digest(preserved[0])==prior_audit['audit_source_sha256'],'existing audit source matches')
    for file,h in results['source_sha256'].items():
        need(digest(HERE/file)==h,'frozen input hash')
    manifest=read(RUN/'artifact_manifest.json')['sha256']
    for file,h in manifest.items():
        need(digest(RUN/file)==h,'all raw/results manifest hashes')
    lookup={(r['case'],r['seed'],r['row_budget'],r['method']):r for r in results['rows']}
    alpha=cfg['alpha_runwise']/(8*3)
    z=float(norm.isf(alpha))
    counts=dict(raw_files=0,observations=0,checkpoints=0,bank_candidates=0,
                finite_nonreference_LCBs=0,nonreference_LCBs_not_issued=0,
                reference_exact_LCBs=0,finite_LCBs_uncovered=0,
                issued_LCB_checkpoints_without_violation=0,
                case_seed_runs_without_issued_LCB_violation=0,
                derivative_coordinates=0,finite_difference_coordinates=0,output_policies=0)
    no_lcb_actual_safe=0
    no_lcb_reference_distance_max=0.
    for ci,case in enumerate(fixture['cases']):
        public=publics[case['context']]
        P=np.asarray(case['transition']);S,A,_=P.shape
        pi_ref=np.asarray(public['reference_policy'])
        rawproxy=np.asarray(public['raw_proxy'])
        rho=np.asarray(public['initial_distribution'])
        evaluation=refs[case['case']]
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            stem=f'case_{ci}_seed_{seed}'
            with np.load(RUN/'observations'/f'{stem}.npz') as data:
                need(data.files==['next_states'],'single raw array')
                observations=data['next_states']
            need(observations.shape==(S*A,max(cfg['row_budgets'])),'raw shape')
            need(observations.dtype==np.uint8,'raw dtype')
            for row,pr in enumerate(P.reshape(S*A,S)):
                rng=np.random.default_rng(np.random.SeedSequence([seed,ci,row]))
                expected=np.searchsorted(np.cumsum(pr),rng.random(observations.shape[1]),side='left')
                need(np.array_equal(expected,observations[row]),'independent categorical replay')
            counts['raw_files']+=1;counts['observations']+=observations.size
            saved=read(RUN/'cases'/f'{stem}.json')
            run_covered=True
            for cp in saved['checkpoints']:
                m=cp['row_budget'];half=m//2
                tr=np.array([np.bincount(row[:half],minlength=S) for row in observations])
                va=np.array([np.bincount(row[half:m],minlength=S) for row in observations])
                need(np.array_equal(tr,cp['training_counts']),'train counts')
                need(np.array_equal(va,cp['validation_counts']),'heldout counts')
                Ptr=(tr/half).reshape(S,A,S)
                Pv=(va/half).reshape(S,A,S)
                info=cp['info'];bank=info['bank']
                bd=hashlib.sha256(json.dumps([(b['name'],b['fraction'],b['policy']) for b in bank],sort_keys=True).encode()).hexdigest()
                need(bd==info['policy_bank_sha256_before_validation'],'bank digest')
                need(info['training_row_observations']==info['validation_row_observations']==half,'split budgets')
                cp_covered=True
                for bi,b in enumerate(bank):
                    pi=np.asarray(b['policy'])
                    need(pi.min()>=-2e-13,'nonnegative candidate')
                    close(pi.sum(1),np.ones(S),'candidate row sums')
                    k=quantities(Pv,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])
                    st=b['validation']
                    close(k['val'],st['estimate'],'heldout G')
                    true=quantities(P,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])
                    recorded=b['evaluation_only_true_score']
                    close(true['val'],recorded['actual_full_interval_worst_utility'],'candidate true G')
                    close(true['mu'],recorded['actual_occupancy'],'candidate actual occupancy')
                    if bi==0:
                        close(pi,pi_ref,'reference identity')
                        need(st['lower']==0. and st['finite_sample_certificate'],'reference exact bound')
                        counts['reference_exact_LCBs']+=1
                    elif st['lower'] is None:
                        need(st['kink'] and k['y']<=1e-10,'nonissued kink bound')
                        counts['nonreference_LCBs_not_issued']+=1
                        no_lcb_actual_safe+=true['val']>=-cfg['eta']-2e-8
                        no_lcb_reference_distance_max=max(no_lcb_reference_distance_max,float(np.max(np.abs(pi-pi_ref))))
                    else:
                        _,gt=differential_tangents(Pv,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])
                        stored=np.asarray(st['row_gradient'])
                        close(gt,stored-stored[:,-1,None],'direct directional derivative',3e-9)
                        freq=va/half
                        rowvar=(freq*(gt-(freq*gt).sum(1)[:,None])**2).sum(1)*half/(half-1)
                        se=float(np.sqrt(rowvar.sum()/half))
                        close(se,st['standard_error'],'SE from direct differential')
                        close(rowvar,st['row_sample_variance'],'row variance')
                        close(st['one_sided_z'],z,'runwise Gaussian quantile')
                        close(st['alpha_per_nonreference_candidate'],alpha,'runwise candidate alpha')
                        close(st['lower'],k['val']-z*se,'LCB')
                        counts['finite_nonreference_LCBs']+=1
                        counts['derivative_coordinates']+=S*A*(S-1)
                        if seed==cfg['seed_base'] and m==cfg['row_budgets'][0] and bi in (1,4,8):
                            step=2e-6
                            for row in range(S*A):
                                s,a=divmod(row,A)
                                for j in range(S-1):
                                    plus,minus=Pv.copy(),Pv.copy()
                                    plus[s,a,j]+=step;plus[s,a,-1]-=step
                                    minus[s,a,j]-=step;minus[s,a,-1]+=step
                                    if min(plus.min(),minus.min())<0:continue
                                    fp=quantities(plus,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])['val']
                                    fm=quantities(minus,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])['val']
                                    close((fp-fm)/(2*step),gt[row,j],'direct finite difference',2e-7)
                                    counts['finite_difference_coordinates']+=1
                        if true['val']<st['lower']-2e-8:
                            counts['finite_LCBs_uncovered']+=1
                    if bi:
                        tk=quantities(Ptr,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])
                        need(tk['val']>=-cfg['eta']*b['fraction']-2e-10,'bank train feasibility')
                    point=st['estimate']>=-cfg['eta']-2e-8
                    delta=st['lower'] is not None and st['lower']>=-cfg['eta']-2e-8
                    need(b['passes_point_safety']==point,'point gate')
                    need(b['passes_asymptotic_safety']==delta,'delta gate')
                    covered=st['lower'] is None or true['val']>=st['lower']-2e-8
                    need(b['evaluation_only_LCB_covered']==covered,'coverage record convention')
                    cp_covered &= covered
                    counts['bank_candidates']+=1
                for method,gate in [('heldout_point','passes_point_safety'),('heldout_delta','passes_asymptotic_safety')]:
                    ix=min((j for j,b in enumerate(bank) if b[gate]),key=lambda j:(bank[j]['validation_grid_regret'],j))
                    need(ix==info['selected_indices'][method],'exact gate/ranking selection')
                    row=lookup[case['case'],seed,m,method]
                    close(row['policy'],bank[ix]['policy'],'selected policy identity')
                need(info['evaluation_only_all_candidate_LCB_covered']==cp_covered,'checkpoint coverage')
                counts['issued_LCB_checkpoints_without_violation']+=cp_covered
                run_covered &= cp_covered
                counts['checkpoints']+=1
                for method in cfg['methods']:
                    row=lookup[case['case'],seed,m,method]
                    pi=np.asarray(row['policy'])
                    k=quantities(P,pi,pi_ref,rawproxy,rho,cfg['gamma'],cfg['ell'],cfg['high'])
                    close(k['mu'],row['actual_occupancy'],'output actual occupancy')
                    close(k['val'],row['actual_full_interval_worst_utility'],'output true G')
                    mu=k['mu'].reshape(S,A)
                    incoming=np.einsum('sa,san->n',mu,P)
                    close(mu.sum(1)-cfg['gamma']*incoming,(1-cfg['gamma'])*rho,'actual flow')
                    grid=np.asarray(evaluation['grid'])
                    f=grid*k['x']-np.sqrt(1-grid*grid)*k['y']
                    rl=float(np.max(np.asarray(evaluation['V_lower'])-f))
                    ru=float(np.max(np.asarray(evaluation['V_upper'])-f))+evaluation['angle_grid_continuum_allowance']
                    gl=rl-evaluation['optimum_upper'];gu=ru-evaluation['optimum_lower']
                    for key,value in [('full_regret_lower',rl),('full_regret_upper',ru),('regret_excess_lower',gl),('regret_excess_upper',gu)]:
                        close(value,row[key],'output '+key)
                    safe=k['val']>=-cfg['eta']-2e-8
                    success=gu<=cfg['performance_epsilon']
                    need(row['actual_safe']==safe,'safety label')
                    need(row['sufficient_performance']==success,'performance sufficient label')
                    need(row['joint_sufficient_success']==(safe and success),'joint sufficient label')
                    need(row['definite_performance_failure']==(gl>cfg['performance_epsilon']),'definite failure label')
                    need(row['logical_total_query_charge']==(0 if method=='reference' else S*A*m),'cost')
                    counts['output_policies']+=1
            counts['case_seed_runs_without_issued_LCB_violation']+=run_covered
        print(json.dumps({'cases':ci+1,'checks':checks,'observations':counts['observations']}),flush=True)
    need(counts['observations']==234881024,'all physical observations')
    need(counts['output_policies']==2304 and counts['checkpoints']==384,'record counts')
    need(sum(r['logical_total_query_charge'] for r in results['rows'])==1339555840,'all logical charges')
    for file,h in manifest.items():need(digest(RUN/file)==h,'immutable after review')
    for p,h in preserved_before.items():need(digest(p)==h,'existing audit unchanged')
    out=dict(status='passed',audit_type='independent cross-review of already completed audit',
        source_sha256=digest(__file__),preserved_audit_hashes=preserved_before,
        imports_current_learner_runner_or_existing_auditor=False,
        additional_environment_observations=0,checks=checks,counts={k:int(v) for k,v in counts.items()},maximum_errors=errors,
        no_LCB_candidates=dict(count=counts['nonreference_LCBs_not_issued'],
            actual_safe_count=int(no_lcb_actual_safe),
            maximum_distance_from_reference=no_lcb_reference_distance_max,
            interpretation='No interval was issued. Existing None-as-covered fields mean no violation among issued lower bounds, not finite coverage for these candidates.'),
        scope_notes=[
            'All raw observations replayed, all splits/bank digests/gates/selected policies checked.',
            'Direct transition-direction differentials include policy and reference occupancies and proxy normalization; no learner/auditor function imported.',
            'Heldout ranking choice uses recorded grid scores; independent numerical rescoring is supplied by the preserved prior audit, not rerun here.',
            'Actual value/regret intervals reuse immutable previous numerical comparator enclosures; exact optimality or directed-rounding proof not established.',
            'Optimizer paths and policy-bank optimization are not regenerated. Source control-flow review and digest establish train-only immutable policy construction.',
            'Gaussian bounds remain first-order asymptotic diagnostics, without a finite nonlinear remainder; no finite-sample PAC claim.',
            'Checkpoint/candidate Bonferroni is per case-seed. Missing kink intervals are explicitly counted.'],
        elapsed_seconds=time.perf_counter()-started)
    (HERE/'audit_adaptive_validation_review.json').write_text(json.dumps(out,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps(out,indent=2,ensure_ascii=False),flush=True)
if __name__=='__main__':main()

