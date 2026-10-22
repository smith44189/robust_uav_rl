"""Frozen results, issued-bound diagnostics and conservative-floor assessment."""
from pathlib import Path
import hashlib,json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from adaptive_core import geometry,occupancy

HERE=Path(__file__).resolve().parent;PRIOR=HERE.parent/'nearcritical_validation_2026-10-14'
def read(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()

def main():
    result=read(HERE/'run_01/results.json');cfg=result['protocol'];models=read(PRIOR/'generic_models.json')
    public={c['name']:c for c in models['contexts']};cases={c['case']:c for c in models['cases']}
    coverage=[];floor_rows=[];candidate_counts={'reference':0,'issued':0,'kink_no_bound':0};timing=[]
    for p in sorted((HERE/'run_01/cases').glob('*.json')):
        job=read(p);name=job['rows'][0]['case'];pub=public[cases[name]['context']]
        S,A=pub['states'],pub['actions'];raw=np.array(pub['raw_proxy']);ref=np.array(pub['reference_policy']);rho=np.array(pub['initial_distribution'])
        for checkpoint in job['checkpoints']:
            m=checkpoint['row_budget'];info=checkpoint['info'];timing.append(info['total_seconds'])
            train=np.array(checkpoint['training_counts'])/(m//2);validation=np.array(checkpoint['validation_counts'])/(m//2)
            ctx=geometry(train.reshape(S,A,S),raw,ref,rho,cfg['gamma'])
            # Per-checkpoint allocation for a FORMAL model-event supplement,
            # not the Gaussian gate used by the frozen policy selector.
            delta_model=cfg['alpha_runwise']/(2*len(cfg['row_budgets']))
            radius=min(2.,float(np.max(abs(train-validation).sum(1)))+
                       np.sqrt(2*(S*np.log(2)+np.log((S*A)/delta_model))/(m//2)))
            B=cfg['gamma']/(1-cfg['gamma']);R=float(max(abs(raw)))
            qfloor=float(min(ctx['q'])-B*radius)
            vfloor=float(ctx['sigma']**2-3*R*R*B*radius)
            for item in info['bank']:
                if item['name']=='reference':candidate_counts['reference']+=1;continue
                stat=item['validation']
                if stat['lower'] is None:candidate_counts['kink_no_bound']+=1
                else:
                    candidate_counts['issued']+=1
                    coverage.append(bool(item['evaluation_only_LCB_covered']))
                mu=occupancy(ctx['P'],np.array(item['policy']),rho,cfg['gamma'])
                numerator=float(raw@(mu-ctx['q']))
                status='support_floor_fail' if qfloor<=0 else 'variance_floor_fail' if vfloor<=0 else 'pending'
                yfloor=None
                if status=='pending':
                    sigma=np.sqrt(vfloor)
                    X0=min(2*R/sigma,np.sqrt(1/qfloor-1))
                    X1=2*R*B/sigma+3*R**3*B/sigma**3
                    W1=B*(2/qfloor+1/qfloor**2);Z1=W1+2*X0*X1
                    z=(mu-ctx['q'])/ctx['D'];x=ctx['v']@z
                    y2=float(np.linalg.norm(z-x*ctx['v'])**2)
                    yfloor=y2-Z1*radius
                    status='nonnegative_x_not_certified' if numerator-2*R*B*radius<0 else 'y_floor_fail' if yfloor<=0 else 'floors_pass'
                floor_rows.append({'case':name,'row_budget':m,'candidate':item['name'],'anchor_radius':radius,
                                   'q_floor':qfloor,'proxy_variance_floor':vfloor,'y_squared_floor':yfloor,'status':status})
    largest=[g for g in result['groups'] if g['row_budget']==max(cfg['row_budgets'])]
    fractions=[]
    for regime in ['small_defect','large_positive_defect']:
        rr=[r for r in result['rows'] if r['method']=='heldout_delta' and r['row_budget']==max(cfg['row_budgets']) and
            ((abs(r['critical_defect_target'])<.001)==(regime=='small_defect'))]
        fractions.append({'regime':regime,'counts':{str(f):sum(r['selected_budget_fraction']==f for r in rr)
                           for f in [None,*cfg['candidate_budget_fractions']]}})
    output={'status':'completed','actual_environment_queries':0,'largest_budget_groups':largest,
            'issued_nonreference_bound_coverage':{'bounds':len(coverage),'covered':sum(coverage)},
            'candidate_counts':candidate_counts,'null_bound_counts_are_not_validated_intervals':True,
            'selected_budget_fractions':fractions,'formal_local_floor_counts':[
                {'row_budget':m,'status':status,'count':sum(x['row_budget']==m and x['status']==status for x in floor_rows)}
                for m in cfg['row_budgets'] for status in ['support_floor_fail','variance_floor_fail','nonnegative_x_not_certified','y_floor_fail','floors_pass']],
            'formal_local_floor_rows':floor_rows,'formal_supplement_is_not_the_executed_selector':True,
            'median_complete_inference_seconds':float(np.median(timing)),
            'source_sha256':{p:sha(HERE/p) for p in ['run_01/results.json','adaptive_core.py','influence_remainder_audit.md','analyze_adaptive_validation.py']}}
    target=HERE/'analysis_adaptive_validation.json';assert not target.exists()
    target.write_text(json.dumps(output,indent=2,allow_nan=False),encoding='utf-8')
    plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    fig,axes=plt.subplots(1,2,figsize=(11,4.3))
    colors={'all_data_half':'#31a354','all_data_full':'#e6550d','heldout_point':'#969696','heldout_delta':'#3182bd'}
    labels={'all_data_half':'All data, half safety budget','all_data_full':'All data, full safety budget',
            'heldout_point':'Heldout, point estimate','heldout_delta':'Heldout, asymptotic margin'}
    for ax,regime,title in zip(axes,['small_defect','large_positive_defect'],
                             ['Critical defect -0.0001 / 0 / +0.0001','Critical defect +0.01']):
        for method in colors:
            rr=[g for g in result['groups'] if g['regime']==regime and g['method']==method]
            ax.plot([g['row_budget'] for g in rr],[100*g['joint_sufficient_success']/g['checkpoints'] for g in rr],'-o',color=colors[method],label=labels[method])
        ax.set_xscale('log');ax.set_ylim(0,105);ax.grid(alpha=.2)
        ax.set_title(title);ax.set_xlabel('Total observations per row (train + validation)')
        ax.set_ylabel('Joint sufficient success (%)')
    axes[1].legend(fontsize=8,loc='lower right')
    fig.suptitle('Matched query budgets; generic uncertainty margin is asymptotic',fontsize=12)
    fig.tight_layout();fig.savefig(HERE/'adaptive_validation_comparison.png',dpi=170,bbox_inches='tight')
    fig.savefig(HERE/'adaptive_validation_comparison.pdf',bbox_inches='tight');plt.close(fig)
    print(json.dumps({'status':'completed','issued_bounds':len(coverage),'covered':sum(coverage),
                      'formal_local_floor_passes':sum(x['status']=='floors_pass' for x in floor_rows),'nonreference_candidates':len(floor_rows)}))

if __name__=='__main__':main()
