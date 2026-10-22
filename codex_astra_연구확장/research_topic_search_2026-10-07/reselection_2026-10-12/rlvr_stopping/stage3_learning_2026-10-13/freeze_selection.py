"""Choose learning rates on development only, then freeze before confirmation."""
import hashlib
import json
from pathlib import Path

HERE=Path(__file__).resolve().parent


def main():
    output=HERE/'selection_freeze.json'
    if output.exists():raise FileExistsError('existing selection is preserved')
    source=HERE/'development_01'/'results.json';data=json.loads(source.read_text(encoding='utf-8'))
    assert data['status']=='completed';cfg=data['protocol'];choices={};comparators={}
    for case in cfg['cases']:
        name=case['name'];choices[name]={};comparators[name]={}
        for opt in cfg['optimizers']:
            choices[name][opt]={}
            for method in cfg['methods']:
                scored=[]
                for lr in cfg['learning_rate_grids'][opt]:
                    rows=[r for r in data['rows'] if r['case']==name and r['optimizer']==opt and r['method']==method and r['lr']==lr]
                    assert sorted(r['seed'] for r in rows)==sorted(cfg['development_seeds'])
                    scored.append({'lr':lr,'mean_development_auc':sum(r['auc_reward'] for r in rows)/len(rows)})
                best=max(scored,key=lambda r:(r['mean_development_auc'],-r['lr']))
                choices[name][opt][method]=dict(best,all_learning_rates=scored)
            baseline=[m for m in cfg['methods'] if not m.startswith('u8_')]
            comparators[name][opt]=max(baseline,key=lambda m:(choices[name][opt][m]['mean_development_auc'],-cfg['methods'].index(m)))
    result={'date':'2026-10-13','choices':choices,'comparators':comparators,'source_hashes':data['source_hashes'],
            'development_results_sha256':hashlib.sha256(source.read_bytes()).hexdigest(),
            'confirmation_results_seen':False,'selection_metric':cfg['primary_metric']}
    output.write_text(json.dumps(result,ensure_ascii=False,indent=2),encoding='utf-8')
    print(json.dumps({'comparators':comparators,'selected_learning_rates':{case:{opt:{m:v['lr'] for m,v in methods.items()}
       for opt,methods in optimizers.items()} for case,optimizers in choices.items()}},indent=2))


if __name__=='__main__':main()
