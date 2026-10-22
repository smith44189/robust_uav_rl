"""Frozen finite-sample certificate audit. No defender or attacker training."""
import hashlib
import json
import sys
import time
from pathlib import Path
import numpy as np
from certificate import certify, radii, policy_value

HERE=Path(__file__).resolve().parent
UPSTREAM=HERE.parent/'stage8_inexact_attacker_screen'
sys.path.insert(0,str(UPSTREAM))
from games import Game, exact_br


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_inputs(protocol):
    games,pairs,hashes=[],[],{}
    for name in protocol['games']:
        path=UPSTREAM/'run_01'/f'game__{name}.npz'
        hashes[str(path.relative_to(UPSTREAM))]=sha(path)
        raw=np.load(path)
        game=Game(name,raw['reward'],raw['transition'],float(raw['gamma']),raw['rho'])
        games.append(game)
        for method in ['gda_r1','gda_r16']:
            path=UPSTREAM/'run_01'/f'{name}__perturbed__eta0.1__{method}.npz'
            hashes[str(path.relative_to(UPSTREAM))]=sha(path)
            trace=np.load(path)
            x,learned_y=trace['x'][-1],trace['y'][-1]
            robust_risk,br,_=exact_br(game,x)
            for kind,y in [('learned',learned_y),('exact_br_control',br)]:
                true_v=policy_value(game.reward,game.transition,game.gamma,x,y)
                true_joint=float(game.rho@true_v)
                backup=(1-game.gamma)*game.reward+game.gamma*np.einsum('sabk,k->sab',game.transition,true_v)
                residual=np.max(np.einsum('sa,sab->sb',x,backup)-true_v[:,None])
                pairs.append({'id':f'{name}__{method}__{kind}','game':name,'defender':method,'attacker':kind,
                              'x':x.tolist(),'y':y.tolist(),'true_risk':robust_risk,'true_joint':true_joint,
                              'true_gap':max(0.,robust_risk-true_joint),
                              'population_residual_bound':max(0.,float(residual/(1-game.gamma)))})
    hashes['games.py']=sha(UPSTREAM/'games.py')
    return games,pairs,hashes


def main():
    protocol=json.loads((HERE/'protocol.json').read_text(encoding='utf-8'))
    folder=HERE/'run_01'
    folder.mkdir(exist_ok=False)
    started=time.perf_counter()
    games,pairs,upstream_hashes=load_inputs(protocol)
    assert len(pairs)==protocol['planned_policy_pairs']
    inputs={'local':{name:sha(HERE/name) for name in ['protocol.json','certificate.py','run_audit.py']},
            'upstream':upstream_hashes}
    (folder/'input_hashes.json').write_text(json.dumps(inputs,indent=2),encoding='utf-8')
    (folder/'policy_pairs.json').write_text(json.dumps(pairs,indent=2),encoding='utf-8')
    counts_shape=(protocol['replicates'],len(games),len(protocol['per_row_sample_sizes']),3,2,2)
    reward_counts=np.zeros(counts_shape,dtype=np.int64)
    transition_counts=np.zeros(counts_shape+(3,),dtype=np.int64)
    records,model_events=[],[]
    for replicate in range(protocol['replicates']):
        for game_index,game in enumerate(games):
            rng=np.random.default_rng(protocol['seed_base']+1000*replicate+game_index)
            rewards=np.zeros_like(game.reward,dtype=np.int64)
            transitions=np.zeros_like(game.transition,dtype=np.int64)
            previous_n=0
            for level,n in enumerate(protocol['per_row_sample_sizes']):
                increment=n-previous_n
                rewards+=rng.binomial(increment,(game.reward+1)/2)
                for row in np.ndindex(game.reward.shape):
                    transitions[row]+=rng.multinomial(increment,game.transition[row])
                previous_n=n
                reward_counts[replicate,game_index,level]=rewards
                transition_counts[replicate,game_index,level]=transitions
                rhat=2*rewards/n-1
                phat=transitions/n
                rrad,prad=radii(n,delta=protocol['confidence']['delta'])
                inside=bool(np.all(np.abs(rhat-game.reward)<=rrad+1e-14)
                            and np.all(np.abs(phat-game.transition)<=prad+1e-14))
                model_events.append({'replicate':replicate,'game':game.name,'n_per_row':n,
                                     'inside_model_confidence':inside})
                for pair in [p for p in pairs if p['game']==game.name]:
                    cert=certify(rhat,phat,game.gamma,np.array(pair['x']),np.array(pair['y']),n,
                                 delta=protocol['confidence']['delta'])
                    accepted=cert['upper']<=protocol['epsilon']
                    records.append({'replicate':replicate,'pair':pair['id'],'game':game.name,
                                    'defender':pair['defender'],'attacker':pair['attacker'],
                                    'n_per_row':n,'transition_samples_per_game':n*game.reward.size,
                                    'true_gap':pair['true_gap'],'inside_model_confidence':inside,
                                    'valid_upper':bool(pair['true_gap']<=cert['upper']+1e-10),
                                    'accepted':accepted,'false_accept':bool(accepted and pair['true_gap']>protocol['epsilon']+1e-10),
                                    **cert})
        if (replicate+1)%10==0:
            print(json.dumps({'replicates':replicate+1,'records':len(records)}),flush=True)
    np.savez_compressed(folder/'sufficient_statistics.npz',reward_successes=reward_counts,
                        transition_counts=transition_counts)
    result={'date':'2026-10-07','records':records,'model_events':model_events,
            'record_count':len(records),'policy_pairs':len(pairs),'replicates':protocol['replicates'],
            'runtime_seconds':time.perf_counter()-started,
            'note':'Counts sampled directly from exact sufficient-statistic distributions; no environment rollouts executed.'}
    (folder/'results.json').write_text(json.dumps(result,indent=2),encoding='utf-8')
    print(json.dumps({k:result[k] for k in ['record_count','policy_pairs','replicates','runtime_seconds']}))


if __name__=='__main__':
    main()
