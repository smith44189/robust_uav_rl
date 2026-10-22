"""Saved-record decomposition of sign effects and stopping margins, no solver."""
from pathlib import Path
import json

ROOT=Path(__file__).resolve().parent
SOURCE=ROOT.parent/'calibration_robustness_2026-10-14'
def read(p): return json.loads(p.read_text(encoding='utf-8'))
def stats(xs):
    xs=list(xs)
    return dict(minimum=min(xs),maximum=max(xs),mean=sum(xs)/len(xs))


def main():
    analysis=read(ROOT/'reanalysis.json'); original=read(SOURCE/'run_01/results.json')
    rows=[r for r in analysis['checkpoints'] if r['arm']=='tight' and r['row_budget']==32768]
    pairs=[]
    for negative in [r for r in rows if r['theta']==-.08]:
        positive=next(r for r in rows if r['theta']==.08 and r['phi']==negative['phi'] and r['seed']==negative['seed'])
        n=negative['active_certificate_cell']; p=positive['active_certificate_cell']
        delta_upper=p['candidate_regret_upper']-n['candidate_regret_upper']
        delta_lower=p['full_same_eta_optimum_lower']-n['full_same_eta_optimum_lower']
        delta_excess=positive['excess_upper']-negative['excess_upper']
        assert abs(delta_excess-(delta_upper-delta_lower))<1e-13
        pairs.append(dict(phi=negative['phi'],seed=negative['seed'],
            positive_minus_negative_regret_upper=delta_upper,
            positive_minus_negative_optimum_lower=delta_lower,
            positive_minus_negative_excess_upper=delta_excess,
            raw_observation_streams_identical=False))
    clipping=[]
    for theta in [-.08,.08]:
        rr=[r for r in rows if r['theta']==theta]
        clipping.append(dict(theta=theta,runs=len(rr),
            intervals_touching_public_theta_boundary=sum(abs(r['theta_interval'][0]+.1)<1e-13 or abs(r['theta_interval'][1]-.1)<1e-13 for r in rr)))
    eta=original['protocol']['learner']['eta']
    selected=[r for r in original['final_rows'] if r['method']=='joint_model_certified' and r['arm']=='tight']
    allselected=[r for r in original['rows'] if r['method']=='joint_model_certified' and r['arm']=='tight']
    out=dict(status='passed_saved_record_diagnostics',date='2026-10-16',
        paired_sign_decomposition=pairs,
        paired_sign_summary=dict(
            regret_upper_difference=stats(r['positive_minus_negative_regret_upper'] for r in pairs),
            optimum_lower_difference=stats(r['positive_minus_negative_optimum_lower'] for r in pairs),
            excess_upper_difference=stats(r['positive_minus_negative_excess_upper'] for r in pairs),
            all_positive_have_larger_candidate_regret_upper=all(r['positive_minus_negative_regret_upper']>0 for r in pairs),
            all_positive_have_even_larger_optimum_lower_gain=all(r['positive_minus_negative_optimum_lower']>r['positive_minus_negative_regret_upper'] for r in pairs)),
        theta_boundary_clipping_at_32768=clipping,
        tight_population_at_32768=dict(
            runs=len(rows),
            actual_safe=sum(r['actual_safe'] for r in original['rows']
                if r['method']=='joint_model_certified' and r['arm']=='tight' and r['row_budget']==32768),
            population_joint_success=sum(r['population_joint_sufficient_success'] for r in original['rows']
                if r['method']=='joint_model_certified' and r['arm']=='tight' and r['row_budget']==32768),
            population_excess_upper=stats(r['population_excess_upper'] for r in rows)),
        final_selected_safety_margins_fraction_of_eta=dict(
            actual=stats((r['actual_worst_utility']+eta)/eta for r in selected),
            certificate=stats((r['certificate_safety_lower']+eta)/eta for r in selected)),
        all_look_selected_safety_margins_fraction_of_eta=dict(
            actual=stats((r['actual_worst_utility']+eta)/eta for r in allselected),
            certificate=stats((r['certificate_safety_lower']+eta)/eta for r in allselected)),
        extra_observations=0,LPs_rerun=0,
        interpretation='Exact algebraic decomposition of saved certificate values, not a causal or minimax lower-bound analysis. Sign pairs share phi and seed labels but use different observed streams.')
    (ROOT/'supplement_diagnostics.json').write_text(json.dumps(out,indent=2),encoding='utf-8')
    print(json.dumps({k:v for k,v in out.items() if k!='paired_sign_decomposition'},indent=2))


if __name__=='__main__':main()
