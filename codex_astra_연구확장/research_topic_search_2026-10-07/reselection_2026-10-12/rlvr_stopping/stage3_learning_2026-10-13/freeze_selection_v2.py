"""Freeze seven-point selection using development only and preserved inputs."""
import json
from pathlib import Path

from grid_extension_runner import HERE, all_hashes, sha


def main():
    output=HERE/'selection_freeze_v2.json'
    if output.exists():raise FileExistsError('existing v2 selection is preserved')
    inputs=['development_01/results.json','development_extension_01/results.json']
    datasets=[json.loads((HERE/name).read_text(encoding='utf-8')) for name in inputs]
    assert all(d['status']=='completed' for d in datasets)
    for data in datasets:
        for path,expected in data['source_hashes'].items():assert sha(Path(path))==expected,path
    cfg=datasets[-1]['protocol'];rows=sum([d['rows'] for d in datasets],[])
    choices={};comparators={};boundary=[]
    for case in cfg['cases']:
        name=case['name'];choices[name]={};comparators[name]={}
        for opt in cfg['optimizers']:
            choices[name][opt]={}
            for method in cfg['methods']:
                scored=[]
                for lr in cfg['learning_rate_grids'][opt]:
                    subset=[r for r in rows if r['case']==name and r['optimizer']==opt and r['method']==method and r['lr']==lr]
                    assert sorted(r['seed'] for r in subset)==sorted(cfg['development_seeds'])
                    scored.append({'lr':lr,'mean_development_auc':sum(r['auc_reward'] for r in subset)/len(subset)})
                best=max(scored,key=lambda r:(r['mean_development_auc'],-r['lr']))
                is_boundary=best['lr'] in [min(cfg['learning_rate_grids'][opt]),max(cfg['learning_rate_grids'][opt])]
                choices[name][opt][method]=dict(best,all_learning_rates=scored,grid_boundary=is_boundary)
                if is_boundary:boundary.append({'case':name,'optimizer':opt,'method':method,'lr':best['lr']})
            baseline=[m for m in cfg['methods'] if not m.startswith('u8_')]
            comparators[name][opt]=max(baseline,key=lambda m:(choices[name][opt][m]['mean_development_auc'],-cfg['methods'].index(m)))
    result={'date':'2026-10-13','choices':choices,'comparators':comparators,'source_hashes':all_hashes(),
            'development_result_hashes':{name:sha(HERE/name) for name in inputs},'selection_v1_sha256':sha(HERE/'selection_freeze.json'),
            'confirmation_results_seen':False,'remaining_grid_boundary_choices':boundary,'selection_metric':cfg['primary_metric'],
            'development_runs':len(rows),'equally_tested_learning_rates':7}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'comparators':comparators,'boundary_choices':boundary,
          'selected_lr':{case:{opt:{m:v['lr'] for m,v in methods.items()} for opt,methods in opts.items()} for case,opts in choices.items()}},indent=2))


if __name__=='__main__':main()
