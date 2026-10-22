"""All-case descriptive plots/report, retaining censored and negative controls."""
import hashlib
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

HERE=Path(__file__).resolve().parent


def main():
    data=json.loads((HERE/'run_02/results.json').read_text());refs=json.loads((HERE/'run_02/references.json').read_text())
    out=HERE/'analysis_01';out.mkdir(exist_ok=True)
    cfg=data['protocol'];eps=sorted(cfg['epsilons'])
    labels={'uniform_functional':'Uniform coordinate CS','lookahead_functional':'Lookahead heuristic',
            'tail_identification_first':'Tail ID first','oracle_tail_known':'Known-tail coordinate oracle',
            'uniform_subset_sum':'Uniform direct subset CS'}
    colors=['#797979','#d55e00','#0072b2','#cc79a7','#009e73']
    fig,axes=plt.subplots(1,2,figsize=(12,4.7),sharey=True)
    for ax,condition in zip(axes,cfg['conditions']):
        for method,color in zip(cfg['methods'],colors):
            means=[];q1=[];q3=[];censored=[]
            for e in eps:
                rr=[r for r in data['rows'] if r['case']==f'{condition}_eps{e:g}' and r['method']==method]
                values=np.asarray([r['samples'] for r in rr]);censor=all(r['censored'] for r in rr)
                means.append(np.nan if censor else np.median(values));q1.append(np.quantile(values,.25));q3.append(np.quantile(values,.75));censored.append(censor)
            ax.plot(eps,means,'o-',color=color,label=labels[method],lw=2 if method=='uniform_subset_sum' else 1.3,ms=4)
            lo=np.asarray(q1);hi=np.asarray(q3);lo[np.asarray(censored)]=np.nan;hi[np.asarray(censored)]=np.nan
            ax.fill_between(eps,lo,hi,color=color,alpha=.12)
            for e,censor in zip(eps,censored):
                if censor:ax.scatter([e],[cfg['max_total_samples']],marker='^',s=75,facecolors='none',edgecolors=color,lw=1.5)
        ax.axhline(cfg['max_total_samples'],color='black',lw=.7,ls='--')
        ax.set_xscale('log');ax.set_yscale('log');ax.set_xticks(eps,[f'{e:g}' for e in eps])
        ax.set(xlabel='Boundary task mean gap epsilon',title='Same-sign boundary tasks' if condition=='positive_boundary' else 'Conflicting-sign boundary tasks')
        ax.grid(alpha=.2);ax.spines[['top','right']].set_visible(False)
    axes[0].set_ylabel('Charged rollouts: median and interquartile range')
    axes[1].annotate('3 feasible methods: 0/32 certified\nat 1M cap (overlapping triangles)',xy=(.003,1e6),xytext=(.0045,5.8e5),fontsize=8,arrowprops={'arrowstyle':'->','lw':.6})
    axes[0].legend(fontsize=8,frameon=False,loc='upper right',bbox_to_anchor=(1,.87))
    fig.suptitle('H4 two-state MDP: bounded-data local derivative certificates (32 seeds)',fontsize=12)
    fig.tight_layout();fig.savefig(out/'sample_cost_vs_gap.png',dpi=180);plt.close(fig)
    summaries=[]
    for group in data['groups']:
        rr=[r for r in data['rows'] if r['case']==group['case'] and r['method']==group['method']]
        summaries.append({**group,'sample_count_q25_q75':np.quantile([r['samples'] for r in rr],[.25,.75]).tolist()})
    positive=[r for r in data['rows'] if r['case']=='positive_boundary_eps0.003']
    subset=np.asarray([r['samples'] for r in positive if r['method']=='uniform_subset_sum'])
    identification=np.asarray([r['samples'] for r in positive if r['method']=='tail_identification_first'])
    rng=np.random.default_rng(26109991);ix=rng.integers(0,32,(5000,32));ratio=identification[ix].mean(1)/subset[ix].mean(1)
    summary={'status':'completed','groups_with_IQR':summaries,
             'positive_eps003_tailID_over_direct_subset_mean_cost_ratio':float(identification.mean()/subset.mean()),
             'descriptive_paired_bootstrap_95_cost_ratio':np.quantile(ratio,[.025,.975]).tolist(),
             'logical_charged_trajectories_all_arms':data['charged_logical_trajectories_all_arms'],
             'actual_unique_generated_trajectories':data['unique_generated_trajectories'],
             'false_certificates':sum(r['false_certificate'] for r in data['rows']),
             'censored_arms':sum(r['censored'] for r in data['rows']),
             'finite_step_negative_control':refs['conflicting_boundary_eps0.003']['finite_step_diagnostic']['0.3'],
             'scope':'Mechanism support for certifying a local functional without full rank identification under independent task rollouts. Strong uniform direct-subset CS beats the lookahead heuristic in positive small-gap cases. No new algorithm, end-to-end learning, CRN-general, or finite-step performance claim.',
             'mandatory_next_comparators':['Stronger sequential pure-exploration/allocation methods','Direct finite candidate-step value evaluation','CRN paired task measurements when simulator supports them'],
             'all_cases_and_methods_retained':True}
    (out/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
    report='''유한 H4 MDP 방향 인증 판별 — 2026-10-07

결론
하위권 경계의 두 task가 같은 정책 개선 방향을 가지면, 정확한 task 순위를 밝히기 전에 task-CVaR의 국소 미분 부호를 인증할 수 있었습니다. 서로 반대 방향이면 이 이점이 사라졌습니다. 그러나 새 lookahead 휴리스틱은 강한 균등 표본 기준선보다 느렸으므로 새 표본 배분 알고리즘의 우월성을 입증한 실험은 아닙니다.

문제와 보장 범위
두 상태·두 행동, 초기 상태0, 네 상태시점과 세 행동으로 이루어진 실제 유한 Markov trajectory를 벡터화해 샘플링했습니다. θ=0의 전역 Bernoulli policy를 고정했고 학습은 하지 않았습니다. 네 task 평균을 [.25,.5,.5+epsilon,.75]로 맞추는 offset은 정확한 DP로 환경을 구성할 때만 정했습니다. 실행 가능한 인증 방법은 true mean이나 gradient를 사용하지 않습니다. Return에는 offset이 남아 있으며 score-gradient의 사전 고정 baseline에서만 offset+.15를 뺍니다.

epsilon은 .03,.01,.003이고, positive/conflicting 두 조건을 모두 보존했습니다. Task2와3은 서로 다른 전이 dynamics를 사용하여 공유 난수의 return 차이가 상수로 상쇄되지 않게 했습니다. 기본 접근은 task 간 독립 rollout입니다. 공유 난수를 이용할 수 있는 모든 simulator에서 우월하다고 주장하지 않습니다.

R의 알려진 범위 [offset,offset+.225]와 G의 범위 [-.225,.225]에 Hoeffding 부등식과 모든 정수 sample count의 union bound를 적용했습니다. Gaussian 잡음 가정은 없습니다. Confidence failure level은 방법당 .05이며 전체192case/seed 또는 서로 다른 두 confidence family의 모든 방법에 동시 .95 보장을 주장하지 않습니다.

모든 방법은 최대1,000,000 rollout을 지불하며 같은 task별 IID stream의 prefix를 사용합니다. 비교를 위해 관측을 cache에서 재사용하므로 방법별 논리적 지불 rollout과 실제 생성한 고유 trajectory 수를 구분합니다.

주요 결과 — 32 seeds의 sample-count 중앙값

positive epsilon=.003:
  Uniform coordinate confidence: 173,568
  Lookahead functional heuristic: 127,744
  Tail identification first:      720,640
  Known-tail coordinate oracle:   88,064
  Uniform direct subset CS:       86,016

실행 가능한 functional 세 방법은 모두32/32에서 정확한 tail identification 없이 양의 방향을 인증했습니다. Direct subset CS는 평균 coordinate 구간을 쓰는 대신 같은 n에서 각 두-task gradient 합을 직접 인증하는 강한 기준선입니다. Known-tail oracle은 coordinate 구간을 사용한 진단용이며 최적 통계 oracle이 아닙니다.

conflicting epsilon=.003:
  Uniform coordinate / lookahead / direct subset는 모두32/32에서1M cap까지 인증하지 못했습니다.
  Tail identification first는32/32에서 인증했고 중앙값732,416이었습니다.

epsilon=.03에서는 tail ID와 lookahead가 대략9만 rollout, direct subset가86,016으로 비슷했습니다. 나머지 모든 조건과방법의 수치도 summary.json에 있습니다. 총960arm 중96개는 cap에서 censored되었고, false certificate 및 관측한 confidence event 위반은0이었습니다. 이 관측0건이 이론적 확률 보장의 경험적 증명은 아닙니다.

국소 방향과 실제 정책 step의 구분
모든 조건의 θ=0 true task-CVaR derivative는 .00796875로 양수입니다. 하지만 conflicting epsilon=.003에서 θ를+.3만큼 바꾸면 true task-CVaR gain은−.00153037입니다. 따라서 방향 인증을 임의 크기의 실제 성능 개선 보장으로 읽으면 안 됩니다. 직접 후보 step을 평가하는 방법과의 비교가 필요합니다.

검증과 보존
Matrix-DP, complex-step derivative, 64-path score reference, CRN pair-state moment DP 및 모든 저장 confidence history를 대조했습니다. 독립 구현으로12개 고정 case/seed의 trajectory prefix를 다시 생성했습니다. 입력 해시와 모든 집계를 보존했습니다. JSON int64 직렬화 오류가 있었던 run_01은 소스/부분NPZ와 함께 보존했고, 메타데이터 cast만 수정한 run_02가 최종 원자료입니다. 환경·CI·방법 설정은 바꾸지 않았습니다.

산출물
protocol.json, run_mdp.py, run_02/results.json, run_02/references.json
verify_mdp.py, verification_results.json
analysis_01/summary.json, analysis_01/sample_cost_vs_gap.png

현재 의미
이는 작은 gap 자체보다 부호 판정에 영향을 주는 task 간 gradient 차이가 중요한 경우가 있다는 조건부 양의 증거입니다. 별도 새 정책 학습 성능, 기존 순차검정·순수탐색보다 좋은 알고리즘, top-tier novelty까지 확인된 것은 아닙니다. 강한 순차 배분법, 직접 step-value 평가, 가능한 경우 CRN 비교가 다음 판단 기준입니다.
'''
    (out/'MDP_방향인증_결과_2026-10-07.txt').write_text(report,encoding='utf-8')
    print(json.dumps({k:summary[k] for k in ['logical_charged_trajectories_all_arms','actual_unique_generated_trajectories','false_certificates','censored_arms','positive_eps003_tailID_over_direct_subset_mean_cost_ratio','descriptive_paired_bootstrap_95_cost_ratio']},indent=2))


if __name__=='__main__':main()
