"""Independent saved-output audit: no producer imports and no random draws.

Population occupancies are solved one policy at a time. Continuous-r maximization
uses the angle representation rather than producer stationary-point code.
Certificates are reconstructed from saved primal/dual points; no SLSQP is run.
"""
from __future__ import annotations
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
from scipy.optimize import linprog
from scipy.stats import t

HERE=Path(__file__).resolve().parent
class Checks:
    def __init__(self): self.calls=0; self.scalars=0; self.max_error=0.
    def ok(self,test,label):
        self.calls+=1
        if not bool(test): raise AssertionError(label)
    def close(self,a,b,label,tol=2e-10):
        aa,bb=np.asarray(a,float),np.asarray(b,float)
        self.ok(aa.shape==bb.shape,label+' shape')
        err=float(np.max(np.abs(aa-bb))) if aa.size else 0.
        self.max_error=max(self.max_error,err); self.scalars+=aa.size
        self.ok(np.isfinite(err) and err<=tol,label+': '+str(err))
C=Checks()
def read(p): return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p): return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def occ(P,pi,d0,gamma):
    T=np.zeros((len(d0),len(d0)))
    for s in range(len(d0)):
        for a in range(P.shape[1]): T[s]+=pi[s,a]*P[s,a]
    # Solve the discounted flow by the transposed linear system.
    d=np.linalg.solve(np.eye(len(d0))-gamma*T.T,(1-gamma)*d0)
    mu=np.concatenate([d[s]*pi[s] for s in range(len(d0))])
    C.close(mu.sum(),1.,'occupancy mass')
    C.ok(mu.min()>-1e-12,'nonnegative occupancy')
    return mu
def parameters(cfg):
    out={}
    base=np.asarray(cfg['base_transitions'],float)
    for row in cfg['cases']:
        kind=row['transitions']
        if kind=='base' if isinstance(kind,str) else False: P=base.copy()
        elif isinstance(kind,str):
            C.ok(kind=='within_state_action_contrast_quarter','known transform')
            P=.75*base.mean(1,keepdims=True)+.25*base
        else: P=np.asarray(kind,float)
        out[row['name']]={'P':P,'gamma':row['discount'],
          'd0':np.asarray(cfg['initial_state_probability'],float),
          'raw':np.asarray(cfg['raw_proxy_reward'],float).ravel()}
    return out
def geometry(par,action1_values):
    P,gamma,d0,raw=par['P'],par['gamma'],par['d0'],par['raw']
    q=occ(P,np.full(P.shape[:2],.5),d0,gamma)
    mean=float(q@raw); R=(raw-mean)/np.sqrt(q@((raw-mean)**2))
    policies=np.asarray(list(itertools.product(action1_values,repeat=len(d0))))
    mus=np.asarray([occ(P,np.c_[1-p,p],d0,gamma) for p in policies])
    x=(mus-q)@R
    # Weighted residual geometry, without importing the producer projector.
    z=(mus-q)/np.sqrt(q)
    residual=z-x[:,None]*(np.sqrt(q)*R)[None,:]
    y=np.linalg.norm(residual,axis=1)
    C.close(y*y,np.maximum(0.,np.sum(z*z,axis=1)-x*x),'chi square decomposition',tol=2e-10)
    return {'q':q,'R':R,'policies':policies,'mu':mus,'x':x,'y':y}
def regrets(geom,ends):
    # r=cos(phi), sqrt(1-r^2)=sin(phi), phi in [acos(hi),acos(lo)].
    x,y=geom['x'],geom['y']; lower,upper=np.arccos(ends[1]),np.arccos(ends[0])
    dx=x[None,:]-x[:,None]; dy=y[:,None]-y[None,:]
    atlow=dx*np.cos(lower)+dy*np.sin(lower)
    athigh=dx*np.cos(upper)+dy*np.sin(upper)
    angle=np.arctan2(dy,dx)
    interior=(angle>=lower)&(angle<=upper)
    pair=np.maximum(atlow,athigh)
    pair=np.maximum(pair,np.where(interior,dx*np.cos(angle)+dy*np.sin(angle),-np.inf))
    return pair.max(1)
def expected_model_calls(method,steps,checkpoints,cfg):
    if method in ('value_sensitive_plugin','decision_sensitive_plugin'):
        nonforced=sum(i%cfg['every_nth_batch_is_least_sampled_row']!=0 for i in range(steps))
        return checkpoints+25*nonforced
    return checkpoints
def key(row): return row['case'],row['method'],row['seed'],row['budget']
def verify_run(folder,cfgfile,protected):
    cfg=read(HERE/cfgfile); run=HERE/folder
    result,prov=read(run/'results.json'),read(run/'provenance.json')
    C.ok(result['status']=='completed',folder+' completed')
    for f,h in prov['source_hashes'].items(): C.ok(sha(HERE/f)==h,folder+' source '+f)
    cases=parameters(cfg)
    geometries={name:geometry(p,cfg['policy_action1_probabilities']) for name,p in cases.items()}
    true={name:regrets(g,cfg['correlation_interval']) for name,g in geometries.items()}
    refs={r['case']:r for r in read(run/'references.json')}
    for name,g in geometries.items():
        C.close(refs[name]['true_ref_occupancy'],g['q'],folder+' true q')
        C.close(refs[name]['true_regrets'],true[name],folder+' all population regrets')
        C.close(refs[name]['true_menu_optimum'],true[name].min(),folder+' true optimum')
        rs=np.asarray(cfg['correlation_interval'])
        f=g['x'][:,None]*rs-g['y'][:,None]*np.sqrt(1-rs*rs)
        C.close((f.max(0)-f).max(1).min(),true[name].min(),folder+' endpoint reduction')
        if 'transition' in refs[name]: C.close(refs[name]['transition'],cases[name]['P'],'stored true P')
    rows=result['rows']; lookup={key(r):r for r in rows}
    expected=len(cases)*cfg['seeds']*len(cfg['methods'])*len(cfg['budgets'])
    C.ok(len(rows)==len(lookup)==expected,folder+' row cardinality')
    expected_keys=set(itertools.product(cases,cfg['methods'],range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']),cfg['budgets']))
    C.ok(set(lookup)==expected_keys,folder+' exact case seed method budgets')
    physical=0; logical=0; rawrowcount=0; dense_index_differences=0; auc={}
    for name,g in geometries.items():
        for seed in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds']):
            path=run/'cases'/name/('seed_'+str(seed)+'.json')
            raw=read(path); rawrowcount+=len(raw['rows'])
            for r in raw['rows']: C.ok(r==lookup[key(r)],folder+' raw consolidated identity')
            final_counts=[]
            for method in cfg['methods']:
                prev=None; losses=[]
                for j,budget in enumerate(cfg['budgets']):
                    r=lookup[name,method,seed,budget]; count=np.asarray(r['counts'],int)
                    C.ok(count.shape==(6,) and np.all(count>=cfg['initial_samples_per_row']),folder+' count shape/min')
                    C.ok(int(count.sum())==budget,folder+' charged budget')
                    C.ok(all(isinstance(v,int) for v in r['counts']),folder+' integer counts')
                    if j==0: C.close(count,np.full(6,cfg['initial_samples_per_row']),'pilot counts',0.)
                    else:
                        C.ok(np.all(count>=prev),'monotone counts')
                        batch=(budget-cfg['budgets'][j-1])//cfg['allocations_per_budget_extension']
                        inc=count-prev
                        C.ok(np.all(inc%batch==0) and inc.sum()==batch*cfg['allocations_per_budget_extension'],'integer allocation batch')
                    prev=count
                    idx=r['selected_policy_index']
                    C.ok(isinstance(idx,int) and 0<=idx<len(g['policies']),'selected index')
                    C.close(r['selected_action1_probabilities'],g['policies'][idx],'selected parameters',0.)
                    C.close(r['true_continuum_regret'],true[name][idx],'true regret selected')
                    C.close(r['true_menu_optimum'],true[name].min(),'true menu optimum')
                    C.close(r['excess_regret'],true[name][idx]-true[name].min(),'true excess identity')
                    C.ok(r['selected_menu_optimal']==bool(true[name][idx]-true[name].min()<1e-10),'optimal flag')
                    qhat=np.asarray(r['ref_estimate'])
                    C.close(qhat.sum(),1.,'estimated q mass')
                    C.ok(qhat.min()>0,'estimated q full support')
                    C.close(qhat[::2],qhat[1::2],'uniform ref action occupancy')
                    C.close(r['q_l1_error'],np.abs(qhat-g['q']).sum(),'q error identity')
                    C.ok(r['maximum_endpoint_utility_error']>=0 and r['maximum_continuum_contrast_error']>=0,'error diagnostics nonnegative')
                    steps=j*cfg['allocations_per_budget_extension']
                    C.ok(r['allocation_steps']==steps,'allocation count')
                    C.ok(r['model_evaluations_so_far']==expected_model_calls(method,steps,j+1,cfg),'actual endpoint model call count')
                    C.ok(r['wall_seconds_so_far_shared_sampler']>=0,'wall time nonnegative')
                    if method in ('uniform_plugin','dense_uniform_plugin'):
                        C.close(count,np.full(6,budget//6),'uniform balance',0.)
                    losses.append(r['excess_regret'])
                final_counts.append(prev)
                auc[name,method,seed]=float(np.trapz(losses,x=np.log(cfg['budgets']))/np.log(cfg['budgets'][-1]/cfg['budgets'][0]))
            expected_generated=np.max(final_counts,axis=0)
            C.close(raw['generated_per_row'],expected_generated,'shared maximum prefixes',0.)
            C.ok(raw['unique_generated_transitions']==int(expected_generated.sum()),'physical generation count')
            C.ok(raw['logical_transition_charges_final_arms']==len(cfg['methods'])*max(cfg['budgets']),'logical arm charge')
            physical+=raw['unique_generated_transitions'];logical+=raw['logical_transition_charges_final_arms']
            for budget in cfg['budgets']:
                u=lookup[name,'uniform_plugin',seed,budget]; d=lookup[name,'dense_uniform_plugin',seed,budget]
                for field in ['counts','ref_estimate','q_l1_error','maximum_endpoint_utility_error']:
                    C.close(u[field],d[field],'dense uniform common data '+field,0.)
                C.close(u['estimated_endpoint_regret'],d['estimated_endpoint_regret'],'dense endpoint optimal value')
                if u['selected_policy_index']!=d['selected_policy_index']: dense_index_differences+=1
    C.ok(rawrowcount==len(rows),'all raw rows covered')
    C.ok(physical==result['unique_generated_transitions'],'overall physical cost')
    C.ok(logical==result['logical_transition_charges_final_arms'],'overall logical cost')
    if 'groups' in result:
        for group in result['groups']:
            a=np.asarray([auc[group['case'],group['method'],s] for s in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds'])])
            C.close(group['mean_primary'],a.mean(),'diagnostic primary AUC')
            rr=[[lookup[group['case'],group['method'],s,b]['excess_regret'] for b in cfg['budgets']] for s in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds'])]
            C.close(group['mean_excess_by_budget'],np.mean(rr,axis=0),'diagnostic means')
            C.close(group['sd_excess_by_budget'],np.std(rr,axis=0,ddof=1),'diagnostic sd')
        critical=t.ppf(1-.05/(2*len(cases)*3),cfg['seeds']-1)
        for comp in result['comparisons']:
            a=np.asarray([auc[comp['case'],comp['baseline'],s]-auc[comp['case'],'decision_sensitive_plugin',s] for s in range(cfg['seed_base'],cfg['seed_base']+cfg['seeds'])])
            se=a.std(ddof=1)/np.sqrt(len(a))
            C.close([comp['paired_mean_gain'],comp['simultaneous95_lower'],comp['simultaneous95_upper']],
                    [a.mean(),a.mean()-critical*se,a.mean()+critical*se],'diagnostic simultaneous interval')
    return {'rows':len(rows),'case_seed_files':len(cases)*cfg['seeds'],'menu_size':len(next(iter(geometries.values()))['policies']),
       'dense_uniform_selected_index_differences':dense_index_differences,
       'unique_physical_transitions':physical,'logical_final_arm_charges':logical,
       'new_samples_generated_by_audit':0},cases,geometries
def independent_linear_geometry(par):
    P,gamma,d0,raw=par['P'],par['gamma'],par['d0'],par['raw']
    q=occ(P,np.full(P.shape[:2],.5),d0,gamma)
    R=(raw-q@raw)/np.sqrt(q@((raw-q@raw)**2))
    n=len(q); ns=len(d0)
    # Each column is the weighted residual of a unit mass atom.
    B=np.column_stack([(np.eye(n)[:,j]-q-q*R*R[j])/np.sqrt(q) for j in range(n)])
    E=np.zeros((ns,n))
    for s in range(ns):
        for a in range(P.shape[1]):
            E[:,s*P.shape[1]+a]=-gamma*P[s,a];E[s,s*P.shape[1]+a]+=1
    b=(1-gamma)*d0
    return q,R,B,E,b
def audit_certificate(ref,par,geom,label):
    q,R,B,E,b=independent_linear_geometry(par)
    for field,value in [('reference_occupancy',q),('normalized_proxy',R),('orthogonal_density_operator',B),('flow_matrix',E),('flow_rhs',b)]:
        C.close(ref[field],value,label+' '+field)
    def feasible_mu(obj):
        mu=np.asarray(obj['occupancy']); pi=np.asarray(obj['policy'])
        C.ok(mu.min()>=-1e-12,label+' nonnegative mu')
        C.close(E@mu,b,label+' flow')
        C.close(mu.sum(),1.,label+' mass')
        C.close(pi.sum(1),np.ones(3),label+' policy probability')
        C.ok(pi.min()>=0 and pi.max()<=1,label+' policy legal')
        C.close(mu,occ(par['P'],pi,par['d0'],par['gamma']),label+' policy reconstruction')
        return mu
    def dual(obj,rs,bench):
        c=obj['dual_certificate'];alpha=np.asarray(c['alpha']);w=np.asarray(c['norm_dual_vector']);lam=np.asarray(c['flow_potential'])
        C.ok(alpha.min()>=0,label+' dual alpha')
        C.close(alpha.sum(),1.,label+' dual simplex')
        radius=float(alpha@np.sqrt(1-rs*rs));length=np.linalg.norm(w)
        C.ok(length<=radius+2e-12,label+' dual norm ball')
        cost=-(alpha@rs)*R+B.T@w; slack=cost-E.T@lam
        C.ok(slack.min()>=-2e-11,label+' dual flow slack sign')
        lb=float(alpha@bench+b@lam)
        C.close([c['norm_radius'],c['norm_dual_length'],c['minimum_dual_slack'],c['lower_bound_convex_objective']],
                [radius,length,slack.min(),lb],label+' saved dual values')
        lp=linprog(cost,A_eq=E,b_eq=b,bounds=(0,None),method='highs')
        C.ok(lp.success,label+' independent occupancy LP')
        C.ok(float(alpha@bench+lp.fun)>=lb-2e-9,label+' dual LB <= supporting LP value')
        return lb
    ends=np.asarray(ref['interval'])
    vl=[];vu=[];endpoint_gaps=[]
    for endpoint,r in zip(ref['endpoint_benchmarks'],ends):
        mu=feasible_mu(endpoint); value=r*(mu@R)-np.sqrt(1-r*r)*np.linalg.norm(B@mu)
        lb=dual(endpoint,np.asarray([r]),np.zeros(1))
        C.close(endpoint['value_lower'],value,label+' endpoint primal lower')
        C.close(endpoint['value_upper'],-lb,label+' endpoint dual upper sign')
        gap=-lb-value;C.close(endpoint['global_gap'],gap,label+' endpoint gap')
        C.ok(-2e-11<=gap<=ref['certificate_tolerance'],label+' endpoint certificate tight')
        vl.append(value);vu.append(-lb);endpoint_gaps.append(gap)
        menuvalues=r*geom['x']-np.sqrt(1-r*r)*geom['y']
        C.ok(np.max(menuvalues)<=-lb+2e-9,label+' all menu policies below full benchmark UB')
    vl,vu=np.asarray(vl),np.asarray(vu)
    obj=ref['minimax'];mu=feasible_mu(obj)
    payoff=ends*(mu@R)-np.sqrt(1-ends*ends)*np.linalg.norm(B@mu)
    lower=dual(obj,ends,vl);upper=float(np.max(vu-payoff))
    C.close(obj['endpoint_payoffs'],payoff,label+' endpoint payoff')
    C.close(obj['selected_endpoint_regret_lower'],vl-payoff,label+' lower benchmarks direction')
    C.close(obj['selected_endpoint_regret_upper'],vu-payoff,label+' upper benchmarks direction')
    C.close([obj['regret_lower'],obj['regret_upper'],obj['global_gap']],[lower,upper,upper-lower],label+' minimax certificate')
    C.ok(-2e-11<=upper-lower<=ref['certificate_tolerance'],label+' global gap tight')
    C.close(ref['feasibility']['flow_max_abs_error'],np.max(np.abs(E@mu-b)),label+' feasibility field')
    menuvalues=geom['x'][:,None]*ends-geom['y'][:,None]*np.sqrt(1-ends*ends)
    menu_bounds=[float(np.min(np.max(vl-menuvalues,axis=1))),float(np.min(np.max(vu-menuvalues,axis=1)))]
    saved=ref.get('same_full_benchmark_menu_bounds')
    if saved is None:
        saved=[ref['finite_menu_comparison']['menu_optimum_lower'],ref['finite_menu_comparison']['menu_optimum_upper']]
    C.close(saved,menu_bounds,label+' menu endpoint objective bounds')
    C.ok(upper<=menu_bounds[0]+2e-7,label+' expanded decision set endpoint value no worse')
    kappa=1/np.cos((np.arccos(ends[0])-np.arccos(ends[1]))/2)
    return {'case':label,'endpoint_value_gaps':endpoint_gaps,'global_optimum_lower':lower,'global_optimum_upper':upper,
      'global_gap':upper-lower,'selected_policy_continuum_regret_upper_from_kappa':float(upper+(kappa-1)*(upper-lower)),
      'menu_full_benchmark_endpoint_objective_bounds':menu_bounds,
      'menu_scope':'The menu decision set differs from the full comparator set. These are endpoint-objective bounds, not automatically two-sided bounds on menu continuum regret.'}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',default='independent_validation.json');args=parser.parse_args()
    out=(HERE/args.output).resolve();C.ok(out.parent==HERE and not out.exists(),'new local output only')
    started=time.perf_counter()
    # Existing report inventories, their exact file sets, and all scientific
    # inputs used here are snapshotted. New unrelated reports may be added.
    inventories=[HERE.parent/'new_question_screen_2026-10-13/artifact_inventory_question_screen_2026-10-13.json',
       HERE.parent/'reselection_2026-10-12/rlvr_stopping/stage3_learning_2026-10-13/artifact_inventory_learning_2026-10-13.json']
    protected=set()
    inventory_summary=[]
    for inv in inventories:
        data=read(inv);protected.add(inv);C.ok(data['files']==len(data['sha256']),'inventory cardinality')
        for relative,digest in data['sha256'].items():
            p=inv.parent/relative;C.ok(sha(p)==digest,'prior inventory hash '+relative);protected.add(p)
        inventory_summary.append({'inventory':str(inv),'files_verified':len(data['sha256']),'sha256':sha(inv)})
    C.ok(sha(inventories[1])==read(inventories[0])['preserved_learning_inventory_sha256'],'inventory chain')
    for folder in ['run_01','diagnostic_02']:
        protected.update((HERE/folder).rglob('*.json'))
    for name in ['protocol_learning.json','protocol_diagnostic_02.json','run_learning_screen.py','run_diagnostic_extension.py','reference_solver.py','reference_solver_audit.json','full_reference_all_cases.json']:
        protected.add(HERE/name)
    before={str(p):sha(p) for p in protected}
    summary,cases,geoms=verify_run('run_01','protocol_learning.json',protected)
    diag,dcases,dgeoms=verify_run('diagnostic_02','protocol_diagnostic_02.json',protected)
    a=read(HERE/'protocol_learning.json');d=read(HERE/'protocol_diagnostic_02.json')
    C.ok(set(range(a['seed_base'],a['seed_base']+a['seeds'])).isdisjoint(range(d['seed_base'],d['seed_base']+d['seeds'])),'new diagnostic seeds disjoint')
    full=read(HERE/'full_reference_all_cases.json')
    for f,h in full['source_hashes'].items():C.ok(sha(HERE/f)==h,'full reference source '+f)
    certs=[audit_certificate(r,cases[r['case']],geoms[r['case']],r['case']) for r in full['cases']]
    original=read(HERE/'reference_solver_audit.json')
    for f,h in original['source_and_input_hashes'].items(): C.ok(sha(Path(f))==h,'original reference input hash')
    certs.append(audit_certificate(original,cases['balanced'],geoms['balanced'],'original_balanced_reference'))
    for p,h in before.items():C.ok(sha(p)==h,'input remained unchanged '+p)
    result={'status':'passed','date':'2026-10-13','assertion_calls':C.calls,'numeric_scalars_compared':C.scalars,
      'maximum_absolute_numeric_error':C.max_error,'main':summary,'exploratory_diagnostic':diag,
      'full_occupancy_certificates':certs,'prior_inventories':inventory_summary,
      'prior_inventory_listed_files_total':sum(x['files_verified'] for x in inventory_summary),
      'unique_protected_files_unchanged':len(before),'protected_sha256':before,
      'audit_runtime_seconds':time.perf_counter()-started,
      'actual_new_generated_transitions':0,'actual_policy_responses':0,'GPU_used':False,
      'scientific_modules_imported':False,'primal_optimizer_rerun':False,
      'scope_notes':[
       'All 7680 saved rows and 384 case-seed files checked. No transition outcome streams were regenerated.',
       'Per-arm empirical P and categorical outcome counts are not saved, so this audit does not independently replay adaptive allocations or re-estimate empirical P. It verifies saved count contracts and uniform/dense sufficient-statistic equality; code dataflow was reviewed separately.',
       'Reference certification is floating-point primal/dual residual verification, not interval arithmetic. Independent linear programs check the supporting linear objective, without rerunning the producer SLSQP.',
       'Menu-with-full-benchmark values are bounds on its endpoint objective. The full-occupancy global minimax value is certified; an arbitrary approximate selected policy uses the reported kappa extension for continuum regret.',
       'The diagnostic is explicitly exploratory and does not replace the original gate. Cache-confounded arm wall times are not speedup evidence.',
       'Two old inventories list 33 and 7238 scientific/report artifacts. Historical updated-plan pointers are not asserted immutable because those plans were intentionally revised in later stages.'
      ]}
    out.write_text(json.dumps(result,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['status','assertion_calls','numeric_scalars_compared','maximum_absolute_numeric_error','unique_protected_files_unchanged','audit_runtime_seconds']}))
if __name__=='__main__':main()

