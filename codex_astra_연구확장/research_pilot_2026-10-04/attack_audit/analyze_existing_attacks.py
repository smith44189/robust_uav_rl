"""Read-only reanalysis of archived stage23 attacks; writes only beside this file.

Run with Python + NumPy. No simulator, model deserialization or training is used.
Bootstrap intervals condition on each fixed defender and the selected attacks;
they do not quantify uncertainty over defender training seeds or attack search.
"""
from pathlib import Path
import hashlib
import json
import itertools
import numpy as np

OUT = Path(__file__).resolve().parent
ROOT = OUT.parents[2]
BASE = ROOT / 'experiments/phase6_stage23_s1s2_20260916'
PROVENANCE = {}

def register(p):
    p = Path(p)
    if not p.is_absolute(): p = BASE / p
    content = p.read_bytes()
    PROVENANCE[str(p.relative_to(ROOT))] = {'bytes': len(content), 'sha256': hashlib.sha256(content).hexdigest()}
    return content

def read(p):
    return json.loads(register(p).decode('utf-8-sig'))

def emit(name, obj):
    (OUT / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')

PLAN = read('plan.json')
SUM = read('summary.json')
RNG = np.random.default_rng(20261004)
METRICS = ['J_user', 'discounted_J_game', 'discounted_J_user', 'operational_failure', 'duration_s', 'mean_error_m', 'mu_energy_m2s', 'mission_success', 'box_saturation_fraction', 'mean_executed_rate_mps']
CHECKS = []

def validate_raw(raw, victim, eta=None):
    assert raw['seeds'] == PLAN['attack_test_seeds']
    eps = sorted(raw['episodes'], key=lambda r:r['seed'])
    assert [r['seed'] for r in eps] == PLAN['attack_test_seeds']
    if 'spec' in raw:
        assert raw['spec']['victim_sha256'] == victim['checkpoint_sha256']
        assert raw['spec']['gamma'] == PLAN['gamma']
        if eta is not None: assert raw['spec']['eta'] == eta
    # Recompute all available saved means, not just the headline objective.
    for metric in METRICS:
        val = float(np.mean([r[metric] for r in eps]))
        assert np.isclose(val, raw['summary'][metric], rtol=1e-11, atol=1e-8), metric
    return eps

def aggregate(eps):
    return {m:float(np.mean([r[m] for r in eps])) for m in METRICS}

def paired(a, b, metric):
    assert [r['seed'] for r in a] == [r['seed'] for r in b]
    assert np.allclose([r['target'] for r in a], [r['target'] for r in b], rtol=0, atol=0)
    av = np.array([r[metric] for r in a], dtype=float)
    bv = np.array([r[metric] for r in b], dtype=float)
    diff = av-bv
    boot = diff[RNG.integers(0, len(diff), size=(10000,len(diff)))].mean(axis=1)
    return {'n_goals':len(diff), 'mean_a_minus_b':float(diff.mean()),
            'paired_goal_bootstrap_ci95':np.quantile(boot,[.025,.975]).tolist(),
            'a_gt_b_goals':int(np.sum(diff>0)), 'a_eq_b_goals':int(np.sum(diff==0)),
            'percent_of_b_mean':float(100*diff.mean()/bv.mean()) if bv.mean()!=0 else None}

VICTIMS = {v['run']:v for v in SUM['selection']}
checkpoint_checks = []
for name,v in VICTIMS.items():
    actual = hashlib.sha256(register(Path(v['checkpoint']))).hexdigest()
    assert actual == v['checkpoint_sha256']
    checkpoint_checks.append({'victim':name,'sha256':actual,'verified_current_file':True})

# The archive code, not the current working implementation, defines the runs.
for rel in ['robust_uav_rl/tools/run_phase6_stage23.py', 'robust_uav_rl/eval/worst_script_phase6.py', 'robust_uav_rl/eval/mission_phase6.py', 'robust_uav_rl/train_best_response.py', 'robust_uav_rl/envs/jamming_drone_env.py']:
    p=BASE/'source'/rel
    if p.exists(): register(p)
archive_hash_checks=[]
for rel,expected in PLAN['source_sha256'].items():
    p=BASE/'source'/rel
    actual=hashlib.sha256(register(p)).hexdigest()
    archive_hash_checks.append({'path':rel,'expected':expected,'actual':actual,'matches_plan':actual==expected})

game_results=[]
for saved in SUM['game']:
    name=saved['victim']; victim=VICTIMS[name]; eta=saved['eta']
    folder=Path('stage3_game')/name
    paths={'clean':folder/'clean_test.json', 'co_trained':folder/'co_trained_test.json',
           'script':folder/'script_test.json', 'independent_game_br':Path('stage3_br_selection')/(name+'_game')/'test.json',
           'independent_track_br_rescored':folder/'track_br_test.json'}
    arrays={label:validate_raw(read(p),victim,eta) for label,p in paths.items()}
    # Verify that the script was chosen on disjoint validation goals for THIS game objective.
    vals=[]
    for c in PLAN['scripts']:
        raw=read(Path('stage3_script/policies')/name/'validation'/(c['id']+'.json'))
        assert raw['seeds']==PLAN['attack_validation_seeds']
        score=raw['summary']['discounted_J_user' if eta==0 else 'discounted_J_game']
        vals.append((score,c['id']))
    winner=min(vals,key=lambda x:(-x[0],x[1]))[1]
    assert winner==saved['script']['id']
    sel=read(Path('stage3_br_selection')/(name+'_game')/'selection.json')
    assert sel['criterion']=='discounted_J_game'
    assert sel['winner']['score']==max(c['score'] for c in sel['candidates'])
    rawbr=read(paths['independent_game_br'])
    assert rawbr['spec']['attacker_sha256']==sel['winner']['checkpoint_sha256']
    assert hashlib.sha256(register(Path(sel['winner']['checkpoint']))).hexdigest()==sel['winner']['checkpoint_sha256']
    pairs={}
    for a,b in [('script','co_trained'),('independent_game_br','co_trained'),('script','independent_game_br'),('script','clean'),('co_trained','clean')]:
        pairs[a+'__minus__'+b]={m:paired(arrays[a],arrays[b],m) for m in ['discounted_J_game','J_user','operational_failure','duration_s','mu_energy_m2s']}
    game_results.append({'victim':name,'eta':eta,'gamma':PLAN['gamma'],'victim_sha256':victim['checkpoint_sha256'],
                         'script_id':winner,'comparison_objective':'finite-horizon discounted J_game (larger means stronger attack)',
                         'same_checkpoint_goals_eta_gamma':True,'attack_bounds':PLAN['env'],
                         'game_br_selected_checkpoint':sel['winner']['checkpoint'],
                         'means':{k:aggregate(v) for k,v in arrays.items()},'paired_differences':pairs,
                         'interpretation_flag':'baseline_failure_precludes_clean_robustness_interpretation' if aggregate(arrays['clean'])['operational_failure']>=.5 else 'fixed_policy_diagnostic',
                         'raw_paths':{k:str(BASE/p) for k,p in paths.items()}})

track_results=[]
for name,victim in VICTIMS.items():
    folder=Path('stage3_script/policies')/name
    sr=read(folder/'result.json'); selection=read(folder/'selection.json')
    assert sr['policy']['checkpoint_sha256']==victim['checkpoint_sha256']
    assert sr['primary_attack']==selection['primary']
    ranking=selection['validation_ranking']
    assert ranking[0]['candidate']['id']==selection['primary']
    assert ranking[0]['summary']['J_user']==max(r['summary']['J_user'] for r in ranking)
    cross_sel=read(Path('stage3_cross')/name/'selection.json')
    cross_source=cross_sel['primary']['source_victim']
    assert cross_sel['primary']['validation']['J_user']==max(r['validation']['J_user'] for r in cross_sel['validation'])
    paths={'clean':folder/'test/clean.json','script':folder/'test'/(sr['primary_attack']+'.json'),
           'own_track_br':Path('stage3_br_selection')/(name+'_track')/'test.json',
           'validation_selected_cross_br':Path('stage3_cross')/name/'test'/(cross_source+'.json')}
    arrays={k:validate_raw(read(p),victim,2.) for k,p in paths.items()}
    own_sel=read(Path('stage3_br_selection')/(name+'_track')/'selection.json')
    assert own_sel['criterion']=='J_user'
    assert own_sel['winner']['score']==max(c['score'] for c in own_sel['candidates'])
    assert hashlib.sha256(register(Path(own_sel['winner']['checkpoint']))).hexdigest()==own_sel['winner']['checkpoint_sha256']
    diffs={}
    for a,b in [('own_track_br','script'),('validation_selected_cross_br','script'),('validation_selected_cross_br','own_track_br')]:
        diffs[a+'__minus__'+b]={m:paired(arrays[a],arrays[b],m) for m in ['J_user','operational_failure','duration_s','mean_error_m']}
    track_results.append({'victim':name,'training_seed':victim['seed'],'arm':victim['arm'],
                         'victim_sha256':victim['checkpoint_sha256'],'objective':'undiscounted J_user; all attack selection on validation',
                         'selected_cross_source':cross_source,'same_checkpoint_goals':True,
                         'script_checkpoint_provenance':'policy result + archived worker; raw script JSON has no embedded victim spec',
                         'means':{k:aggregate(v) for k,v in arrays.items()},'paired_differences':diffs,
                         'raw_paths':{k:str(BASE/p) for k,p in paths.items()}})

rankings=[]
for seed in [1,2]:
    rows=[r for r in track_results if r['training_seed']==seed]
    order={attack:sorted([r['arm'] for r in rows],key=lambda arm:next(r for r in rows if r['arm']==arm)['means'][attack]['J_user']) for attack in ['clean','script','own_track_br','validation_selected_cross_br']}
    inversions={}
    for a,b in itertools.combinations(order,2):
        inv=[list(pair) for pair in itertools.combinations(order[a],2) if order[b].index(pair[0])>order[b].index(pair[1])]
        inversions[a+'__vs__'+b]={'count':len(inv),'out_of_pairs':10,'reversed_pairs':inv}
    rankings.append({'seed':seed,'increasing_J_user_order':order,'pairwise_inversions':inversions,
                     'warning':'Descriptive cost orders only. Early termination can lower cumulative cost; failure rates must be read alongside. Not an algorithm ranking.'})

counts={kind:sum(r['paired_differences'][kind]['J_user']['mean_a_minus_b']>0 for r in track_results) for kind in ['own_track_br__minus__script','validation_selected_cross_br__minus__script']}
limitations=[
 'No new training or simulator evaluation. Existing 50 held-out goals per fixed checkpoint were reanalyzed.',
 'Goal bootstrap intervals condition on chosen defender and attackers; two training seeds do not support algorithm-level confidence.',
 'All comparisons share nominal box and rate bounds, but realized attack energy is NOT matched.',
 'Game comparisons are within each victim and eta; do not compare eta=0 and eta=2 scores as one common game.',
 'Track BR was trained on discounted cost with timeout bootstrap but selected on finite-episode undiscounted J_user. This training-selection mismatch is retained, not hidden.',
 'Game metrics are finite-horizon and omit timeout bootstrap tail. They are not exploitability, critic calibration, or global optimization-gap certificates.',
 'Cross pool winner was selected on validation. No test-set maximum or test-selected attack is used here.',
 'A stronger available script establishes only a relative finite-candidate shortfall for that fixed controller/objective; it does not identify its general cause.',
 'Different attack families have different search budgets and representations; matched physical bounds are not matched optimization budgets.',
 'No stage4, earlier unselected checkpoint, or different goal split was mixed into these comparisons.'
]
emit('matched_game_comparisons.json',{'comparisons':game_results,'limitations':limitations})
emit('matched_track_and_cross_comparisons.json',{'comparisons':track_results,'counts_out_of_10_fixed_policies':counts,'rankings':rankings,'limitations':limitations})
assert not set(PLAN['attack_test_seeds']) & set(PLAN['attack_validation_seeds'])
emit('audit_summary.json',{'data_date':'2026-09-16','reanalysis_date':'2026-10-04','game_fixed_policies':len(game_results),
     'track_fixed_policies':len(track_results),'test_goals_per_policy':50,'bootstrap_resamples':10000,'bootstrap_seed':20261004,
     'matched_environment':PLAN['env'],'attack_validation_goals':PLAN['attack_validation_seeds'],'attack_test_goals':PLAN['attack_test_seeds'],
     'disjoint_attack_validation_test':True,'raw_means_recomputed_and_checked':True,'checkpoint_hash_checks':checkpoint_checks,
     'archived_source_hash_checks':archive_hash_checks,
     'counts_out_of_10':counts,'limitations':limitations})
register(Path(__file__))
emit('source_provenance.json',{'sources':PROVENANCE,'note':'Input files read for this analysis, plus this analysis script; SHA256 over original bytes.'})
for r in game_results:
    print(r['victim'],{k:round(v['discounted_J_game'],3) for k,v in r['means'].items()})
    print('script-co-trained',r['paired_differences']['script__minus__co_trained']['discounted_J_game'])
print('Track counts',counts)
print('Ranks',rankings)
