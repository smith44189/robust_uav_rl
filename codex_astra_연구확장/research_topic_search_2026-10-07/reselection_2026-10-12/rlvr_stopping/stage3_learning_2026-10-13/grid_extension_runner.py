"""One equal-budget development extension and frozen-v2 confirmation."""
import argparse
import concurrent.futures
import json
import time

from learning_screen import HERE, source_hashes, sha, write, train


def all_hashes():
    result=source_hashes()
    for name in ['protocol_grid_extension.json','grid_extension_runner.py','freeze_selection_v2.py']:
        result[str(HERE/name)]=sha(HERE/name)
    return result


def main():
    parser=argparse.ArgumentParser();parser.add_argument('phase',choices=['development','confirmation']);args=parser.parse_args()
    base=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    ext=json.loads((HERE/'protocol_grid_extension.json').read_text(encoding='utf-8'))
    cfg=dict(base);cfg['learning_rate_grids']={opt:base['learning_rate_grids'][opt]+ext['added_learning_rates'][opt] for opt in base['optimizers']}
    hashes=all_hashes();ref=json.loads((HERE/'development_01'/'references.json').read_text(encoding='utf-8'))
    out=HERE/('development_extension_01' if args.phase=='development' else 'confirmation_v2_01');out.mkdir(exist_ok=False)
    selection=None
    if args.phase=='confirmation':
        selection=json.loads((HERE/'selection_freeze_v2.json').read_text(encoding='utf-8'))
        assert selection['source_hashes']==hashes
        for relative,expected in selection['development_result_hashes'].items():assert sha(HERE/relative)==expected
    write(out/'references.json',ref)
    write(out/'provenance.json',{'protocol':cfg,'extension_protocol':ext,'source_hashes':hashes,'phase':args.phase,
          'selection_sha256':sha(HERE/'selection_freeze_v2.json') if selection else None})
    payloads=[];seeds=base['development_seeds'] if selection is None else base['confirmation_seeds']
    for case in base['cases']:
        for opt in base['optimizers']:
            for method in base['methods']:
                lrs=ext['added_learning_rates'][opt] if selection is None else [selection['choices'][case['name']][opt][method]['lr']]
                for lr in lrs:
                    for seed in seeds:payloads.append((cfg,ref,case,opt,method,lr,seed,str(out)))
    started=time.perf_counter();rows=[]
    write(out/'status.json',{'status':'running','completed':0,'total':len(payloads)})
    with concurrent.futures.ProcessPoolExecutor(max_workers=base['workers']) as pool:
        futures=[pool.submit(train,payload) for payload in payloads]
        for future in concurrent.futures.as_completed(futures):
            rows.append(future.result())
            if len(rows)%64==0:
                status={'status':'running','completed':len(rows),'total':len(payloads),'elapsed_seconds':time.perf_counter()-started}
                write(out/'status.json',status);print(json.dumps(status),flush=True)
    assert all_hashes()==hashes
    rows.sort(key=lambda r:(r['case'],r['optimizer'],r['method'],r['lr'],r['seed']))
    result={'status':'completed','phase':args.phase,'rows':rows,'protocol':cfg,'source_hashes':hashes,
            'actual_generated_responses_all_arms':sum(r['actual_generated_responses'] for r in rows),
            'exact_evaluation_generated_responses':0,'runtime_seconds':time.perf_counter()-started,
            'source_hashes_unchanged':True,'extension_before_confirmation':True}
    write(out/'results.json',result);write(out/'status.json',{'status':'completed','completed':len(rows),'total':len(payloads)})
    print(json.dumps({'phase':args.phase,'runs':len(rows),'responses':result['actual_generated_responses_all_arms'],
                      'runtime_seconds':result['runtime_seconds']}),flush=True)


if __name__=='__main__':main()
