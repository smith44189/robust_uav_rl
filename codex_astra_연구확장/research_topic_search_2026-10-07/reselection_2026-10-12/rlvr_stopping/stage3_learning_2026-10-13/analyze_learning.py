"""Frozen primary comparisons and descriptive summaries; no new tuning."""
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.stats import t

HERE=Path(__file__).resolve().parent


def read(path):return json.loads(path.read_text(encoding='utf-8'))
def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def interval(values,alpha):
    x=np.asarray(values);mean=float(x.mean());se=float(x.std(ddof=1)/np.sqrt(len(x)))
    radius=float(t.ppf(1-alpha/2,len(x)-1)*se)
    return {'mean':mean,'lower':mean-radius,'upper':mean+radius,'standard_error':se,'n':len(x),'alpha':alpha}


def main():
    out=HERE/'analysis_01';out.mkdir(exist_ok=False)
    confirm_path=HERE/'confirmation_v2_01'/'results.json'
    freeze_path=HERE/'selection_freeze_v2.json'
    confirm,selection=read(confirm_path),read(freeze_path);cfg=confirm['protocol'];rows=confirm['rows']
    groups=[];primaries=[];same_target=[]
    for case in cfg['cases']:
        name=case['name']
        for opt in cfg['optimizers']:
            subsets={m:sorted([r for r in rows if r['case']==name and r['optimizer']==opt and r['method']==m],key=lambda r:r['seed']) for m in cfg['methods']}
            for method,rr in subsets.items():
                assert [r['seed'] for r in rr]==cfg['confirmation_seeds']
                assert all(r['lr']==selection['choices'][name][opt][method]['lr'] for r in rr)
                groups.append({'case':name,'optimizer':opt,'method':method,'lr':rr[0]['lr'],
                    'auc_reward':interval([r['auc_reward'] for r in rr],.05),
                    'final_reward_mean':float(np.mean([r['final_reward'] for r in rr])),
                    'final_bottom_four_mean':float(np.mean([r['final_bottom_four'] for r in rr])),
                    'final_initial_hard_four_mean':float(np.mean([r['final_initial_hard_four'] for r in rr])),
                    'projection_fraction_mean':float(np.mean([r['projected_updates']/r['optimizer_updates'] for r in rr])),
                    'active_clip_fraction_mean':float(np.mean([r['mean_active_clip_fraction'] for r in rr])),
                    'advantage_seconds_mean':float(np.mean([r['advantage_seconds'] for r in rr])),
                    'gradient_seconds_mean':float(np.mean([r['gradient_seconds'] for r in rr])),
                    'elapsed_seconds_mean':float(np.mean([r['elapsed_seconds'] for r in rr])),
                    'charged_responses_per_run':rr[0]['actual_generated_responses'],
                    'updates_per_run':rr[0]['optimizer_updates'],'grid_boundary':selection['choices'][name][opt][method]['grid_boundary']})
            candidate=subsets[cfg['primary_candidate']];base=selection['comparators'][name][opt];baseline=subsets[base]
            difference=[a['auc_reward']-b['auc_reward'] for a,b in zip(candidate,baseline)]
            ci=interval(difference,.05/4)
            primaries.append({'case':name,'optimizer':opt,'candidate':cfg['primary_candidate'],'comparator':base,
                              'candidate_auc_mean':float(np.mean([r['auc_reward'] for r in candidate])),
                              'comparator_auc_mean':float(np.mean([r['auc_reward'] for r in baseline])),
                              'paired_auc_difference':ci,'material_gain_threshold':.005,
                              'material_gate_passed':ci['mean']>=.005 and ci['lower']>0})
            for method in ['grpo8','repeat4_grpo8','repeat16_grpo8']:
                same_target.append({'case':name,'optimizer':opt,'comparator':method,
                     'difference_auc':float(np.mean([a['auc_reward']-b['auc_reward'] for a,b in zip(candidate,subsets[method])])),
                     'scope':'Descriptive secondary comparison, individually tuned LR; not an additional confirmatory test'})
    development=[]
    for relative in ['development_01/results.json','development_extension_01/results.json']:
        development+=read(HERE/relative)['rows']
    posthoc=[]
    for case in cfg['cases']:
        for opt in cfg['optimizers']:
            for lr in cfg['learning_rate_grids'][opt]:
                for method in ['grpo8','u8_n32','repeat16_grpo8','rloo32']:
                    rr=[r for r in development if r['case']==case['name'] and r['optimizer']==opt and r['lr']==lr and r['method']==method]
                    posthoc.append({'case':case['name'],'optimizer':opt,'lr':lr,'method':method,
                         'auc_mean':float(np.mean([r['auc_reward'] for r in rr])),
                         'projection_fraction_mean':float(np.mean([r['projected_updates']/r['optimizer_updates'] for r in rr])),
                         'scope':'All seven development rates, posthoc diagnostic, no change to frozen primary conclusion'})
    cost={name:read(HERE/name)['actual_generated_responses_all_arms'] for name in
          ['development_01/results.json','development_extension_01/results.json','confirmation_v2_01/results.json']}
    result={'date':'2026-10-13','primary_comparisons':primaries,'groups':groups,'secondary_same_K8_target':same_target,
            'all_development_rate_diagnostics':posthoc,'learning_generated_responses_by_phase':cost,
            'learning_generated_responses_total':sum(cost.values()),
            'adam_practical_gate_passed':all(r['material_gate_passed'] for r in primaries if r['optimizer']=='adam'),
            'new_topic_selected':False,'novelty_established':False,'GPU_or_LLM_training':False,
            'input_hashes':{str(path.relative_to(HERE)):sha(path) for path in [confirm_path,freeze_path,HERE/'protocol.json',HERE/'protocol_grid_extension.json']},
            'analysis_code_sha256':sha(Path(__file__)),
            'scope':'Synthetic shared-parameter response policy. Projection/plateau and LR boundary limit general conclusions. No large-model cost claim.'}
    (out/'summary.json').write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'primary_comparisons':primaries,'learning_responses_total':sum(cost.values()),
                      'adam_practical_gate_passed':result['adam_practical_gate_passed']},indent=2))


if __name__=='__main__':main()
