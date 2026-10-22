"""Population formula illustration; not an environment experiment."""
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


ROOT = Path(__file__).resolve().parent
ell,h,c,d = 5/13,4/5,3/5,4/5
scale=1/np.sqrt(2)
t=np.linspace(0,1,801)
G=scale*np.maximum(1-t,33/65*(1+t))
H=scale*np.maximum(63/65*(1-t),33/65*(1+t))
R=scale*33/65*t
with plt.rc_context({'font.family':'DejaVu Sans','font.size':10,
                     'axes.spines.top':False,'axes.spines.right':False}):
    fig,ax=plt.subplots(1,2,figsize=(11,4.1),layout='constrained')
    ax[0].plot(t,G,label='Common reward regret',color='#155e75',lw=2.5)
    ax[0].plot(t,H,'--',label='Common regret, endpoints only',color='#b45309',lw=2)
    ax[0].plot(t,R,':',label='Robust-value regret',color='#6b7280',lw=2)
    ax[0].axvline(16/49,color='#155e75',alpha=.4,lw=1)
    ax[0].axvline(5/16,color='#b45309',alpha=.4,lw=1)
    ax[0].scatter([0],[scale],color='#be123c',s=30,zorder=4,label='Only exact-safe policy')
    ax[0].set(xlabel='Policy parameter t',ylabel='Regret (normalized reward)',
              title='Different criteria, different optimal policies',xlim=(0,1),ylim=(-.035,.92))
    ax[0].legend(fontsize=8,loc='upper left',frameon=False)
    r=np.linspace(ell,h,801)
    common=scale*(c*r+d*np.sqrt(1-r*r))
    ax[1].plot(r,common,color='#155e75',lw=2.5,label='Common regret at reference')
    ax[1].plot(r,np.zeros_like(r),':',color='#6b7280',lw=2,label='Robust-value regret at reference')
    ax[1].scatter([ell,h],scale*(c*np.array([ell,h])+d*np.sqrt(1-np.array([ell,h])**2)),
                  color='#b45309',s=35,zorder=4,label='Correlation endpoints')
    ax[1].scatter([c],[scale],color='#155e75',s=40,zorder=4)
    ax[1].annotate('Worst case at r = 3/5',xy=(c,scale),xytext=(.49,.52),
                   arrowprops={'arrowstyle':'->','color':'#155e75'},fontsize=9)
    ax[1].set(xlabel='Correlation r',ylabel='Regret (normalized reward)',
              title='The worst correlation can be strictly interior',xlim=(ell,h),ylim=(-.035,.83))
    ax[1].legend(fontsize=8,loc='center',bbox_to_anchor=(.52,.25),frameon=False)
    fig.savefig(ROOT/'criterion_comparison.png',dpi=180)
    fig.savefig(ROOT/'criterion_comparison.svg')
