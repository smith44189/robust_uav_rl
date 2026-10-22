"""Analyze the frozen closing audit; never optimize or modify primary evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

ROOT = Path(__file__).resolve().parent
TOL = 1e-7


def read(p):
    return json.loads(p.read_text(encoding='utf8'))


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--run',type=Path,default=ROOT/'run_01')
    parser.add_argument('--output',type=Path,default=ROOT/'analysis_01')
    args=parser.parse_args()
    run=args.run.resolve();out=args.output.resolve()
    status=read(run/'status.json')
    assert status['status'] not in ('running','interrupted'),status
    data=read(run/'results.json')
    out.mkdir(parents=True,exist_ok=False)
    records=[]
    for item in data:
        if item['status']!='completed':
            records.append(dict(case_id=item['case_id'],status=item['status'],reason=item.get('reason')))
            continue
        ref=item['references'];full=ref['full_history_optimal'];fixed=ref['private_fixed_mixture']
        weights=item['mixture_weights']
        records.append(dict(case_id=item['case_id'],status=item['status'],spec=item['spec'],split=item['split'],
            full=full,fixed_mixture=fixed,trigger_mixture=item['value'],
            alarm=ref['all_stage6_rule_values']['alarm']['optimal_control'],
            fixed_excess=fixed-full,trigger_excess=item['value']-full,
            fixed_excess_percent=100*(fixed-full)/full,trigger_excess_percent=100*(item['value']-full)/full,
            support=[dict(index=i,bits=item['metadata']['triggers'][i],weight=w) for i,w in enumerate(weights) if w>1e-8],
            support_count=sum(w>1e-8 for w in weights),numerical_tolerance=TOL))
    completed=[r for r in records if r['status']=='completed']
    summary=dict(status='completed_analysis',attempted=len(data),completed=len(completed),
        censored=sum(r['status']=='censored' for r in records),failed=sum(r['status']=='failed' for r in records),
        full_optimum_matches=sum(abs(r['trigger_excess'])<=TOL for r in completed),
        positive_trigger_gaps=sum(r['trigger_excess']>TOL for r in completed),
        maximum_absolute_trigger_gap=max((abs(r['trigger_excess']) for r in completed),default=None),
        maximum_positive_trigger_gap_percent=max((r['trigger_excess_percent'] for r in completed),default=None),
        previous_alarm_already_full=sum(abs(r['alarm']-r['full'])<=TOL for r in completed),
        previous_fixed_mixture_already_full=sum(abs(r['fixed_excess'])<=TOL for r in completed),
        equality_already_bracketed_by_subclass=sum(min(abs(r['alarm']-r['full']),abs(r['fixed_excess']))<=TOL for r in completed),
        newly_resolved_case_ids=[r['case_id'] for r in completed if min(abs(r['alarm']-r['full']),abs(r['fixed_excess']))>TOL],
        support_count_range=[min((r['support_count'] for r in completed),default=0),max((r['support_count'] for r in completed),default=0)],
        source_hashes={str(run/'results.json'):sha(run/'results.json'),str(run/'status.json'):sha(run/'status.json'),str(Path(__file__)):sha(Path(__file__))},
        interpretation='Finite known-game value comparison; mixture controls retain full history and private type. Numerical equality is not a general representation theorem. Support counts describe a solver-selected optimum only.',rows=records)
    (out/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf8')
    lines=['| p | 비용 가중치 | 전체 최적 | 고정 일정 혼합 | 단일 alarm + 최적 제어 | 16개 규칙 혼합 | 전체 최적 대비 차이 |',
           '|---:|---|---:|---:|---:|---:|---:|']
    for row in completed:
        lines.append('| '+' | '.join([str(row['spec']['p']),str(row['spec']['weights'])]+[f'{row[k]:.9f}' for k in ('full','fixed_mixture','alarm','trigger_mixture')]+[f"{row['trigger_excess']:.3e}"])+' |')
    for row in records:
        if row['status']!='completed':lines.append(f"\n미완료: {row['case_id']} — {row['status']} ({row.get('reason')})")
    (out/'all_cases_table.md').write_text('\n'.join(lines)+'\n',encoding='utf8')
    if completed:
        plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'svg.fonttype':'none','savefig.dpi':170})
        y=np.arange(len(completed))
        fig,ax=plt.subplots(figsize=(10,7),layout='constrained')
        labels=[f"p={r['spec']['p']:.2f}, w={r['spec']['weights'][0]:.1f}" for r in completed]
        fixed=np.maximum(0,[r['fixed_excess_percent'] for r in completed])
        trigger=np.maximum(0,[r['trigger_excess_percent'] for r in completed])
        ax.barh(y-.15,fixed,height=.28,color='#8796AC',label='Private fixed-schedule mixture')
        ax.barh(y+.15,trigger,height=.28,color='#217F77',label='Private mixture of 16 query triggers')
        ax.scatter(trigger,y+.15,color='#217F77',s=20,zorder=3)
        for i,v in enumerate(trigger):ax.text(v+.25,i+.15,f'{v:.3f}%',va='center',fontsize=8)
        ax.set(yticks=y,yticklabels=labels,xlabel='100 x (restricted loss - full optimum) / full optimum',
               title='Remaining loss above the full optimum: H=3, C=B=1\nBoth mixtures jointly optimize full-history control within each private type')
        ax.invert_yaxis()
        ax.set_xlim(-.6,max(5,float(np.max(fixed))*1.18))
        ax.legend(loc='upper right',fontsize=9)
        ax.text(.99,.02,'w=1.0: (1,1,1); otherwise: (w,w,1)\n13 existing models; no new parameter search',transform=ax.transAxes,ha='right',va='bottom',fontsize=8)
        for ext in ('png','svg'):fig.savefig(out/f'trigger_mixture_gaps.{ext}')
        plt.close(fig)
    print(json.dumps({k:v for k,v in summary.items() if k not in ('rows','source_hashes')},ensure_ascii=False,indent=2))


if __name__=='__main__':main()
