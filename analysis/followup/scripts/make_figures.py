"""Render scientific figures from saved follow-up results; no simulations."""
from pathlib import Path
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np
ROOT=Path(__file__).resolve().parents[1];OUT=ROOT/'figures';OUT.mkdir(exist_ok=True)
LABELS={'complete_correct':'Complete: correct error model','complete_independent':'Complete: independence assumed','complete_high_correlation':'Complete: correlation overstated','complete_understated_noise':'Complete: noise understated','missing_5HT3_propagated':'Missing 5-HT3: uncertainty propagated','missing_5HT3_fixed_placeholder':'Missing 5-HT3: fixed placeholder'}
COLORS=['#2166AC','#00876C','#B35806','#762A83','#6B6B6B','#A23B56']
plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False,'pdf.fonttype':42,'savefig.facecolor':'white'})
def save(fig,name):
    fig.savefig(OUT/(name+'.pdf'),bbox_inches='tight');fig.savefig(OUT/(name+'.png'),dpi=300,bbox_inches='tight');plt.close(fig)
summary=pd.read_csv(ROOT/'results/benchmark/benchmark_summary.csv');y=np.arange(len(summary))[::-1]
fig,axes=plt.subplots(1,2,figsize=(10.5,3.8),gridspec_kw={'width_ratios':[1.2,1]})
for j,r in enumerate(summary.itertuples()):
    axes[0].errorbar(r.coverage*100,y[j],xerr=1.96*r.coverage_mcse*100,fmt='o',color=COLORS[j],capsize=3)
    axes[1].errorbar(r.brier,y[j],xerr=1.96*r.brier_mcse,fmt='s',color=COLORS[j],capsize=3)
axes[0].set_yticks(y,[LABELS[x] for x in summary.method]);axes[1].set_yticks(y,[])
axes[0].axvline(95,color='black',ls='--',lw=1);axes[0].set_xlim(60,100);axes[0].set_xlabel('95% distance-interval coverage (%)')
axes[1].set_xlabel('Multiclass Brier score (lower is better)');axes[0].set_title('A  Coverage of known fixed distances',loc='left',fontsize=11);axes[1].set_title('B  Closest-profile probability accuracy',loc='left',fontsize=11)
for ax in axes:ax.set_ylim(-.7,5.7);ax.grid(axis='x',alpha=.15)
fig.tight_layout(w_pad=2);save(fig,'Fig1_benchmark_performance')
cal=pd.read_csv(ROOT/'results/benchmark/benchmark_calibration.csv');fig,ax=plt.subplots(figsize=(7.5,4.4))
for method,idx in [('complete_correct',0),('complete_high_correlation',2),('complete_understated_noise',3),('missing_5HT3_fixed_placeholder',5)]:
    g=cal[cal.method==method];ax.plot(g.mean_probability,g.observed_frequency,'o-',color=COLORS[idx],label=LABELS[method],ms=4,lw=1.5)
ax.plot([0,1],[0,1],'k--',lw=1);ax.set(xlim=(0,1),ylim=(0,1),xlabel='Mean predicted probability within bin',ylabel='Observed frequency of being truly closest')
ax.legend(loc='lower right',fontsize=8.2,frameon=False);ax.grid(alpha=.15);fig.tight_layout();save(fig,'Fig2_probability_calibration')
u=pd.read_csv(ROOT/'results/source_scenario_union.csv');fig,axes=plt.subplots(1,2,figsize=(9.2,3.6),sharey=True)
for ax,panel,title in zip(axes,['core_6','core_8'],['D2, H1, M1: 6 coordinates','D2, 5-HT3, H1, M1: 8 coordinates']):
    for i,d in enumerate(['asenapine','amisulpride','haloperidol']):
        r=u[(u.panel==panel)&(u.drug==d)].iloc[0];yy=2-i
        ax.hlines(yy,r.distance_lower_pp,r.distance_upper_pp,color=COLORS[i],lw=4);ax.plot([r.distance_lower_pp,r.distance_upper_pp],[yy,yy],'|',color=COLORS[i],ms=11)
        ax.text((r.distance_lower_pp+r.distance_upper_pp)/2,yy+.16,f'{r.distance_lower_pp:.1f} to {r.distance_upper_pp:.1f}',ha='center',fontsize=9)
    ax.set(xlim=(0,75),ylim=(-.5,2.6),xlabel='Distance from olanzapine 5 mg (pp)',title=title);ax.grid(axis='x',alpha=.15)
axes[0].set_yticks([2,1,0],['Asenapine','Amisulpride','Haloperidol']);fig.tight_layout();save(fig,'Fig3_conditional_source_ranges')
p=pd.read_csv(ROOT/'results/missing_parameter_priority.csv');p=p[p.scenario=='published_PK_OLN5.29_AMIputamen'].copy();p['span_pp2']=p.span_sum_squared_fraction*10000/8;p=p.sort_values('span_pp2')
fig,ax=plt.subplots(figsize=(8,3.9));labels=[r.drug.capitalize()+' / '+r.receptor.replace('5HT3','5-HT3') for r in p.itertuples()]
ax.barh(labels,p.span_pp2,color='#2166AC',height=.6)
for i,v in enumerate(p.span_pp2):ax.text(v+25,i,f'{v:.1f}',va='center',fontsize=9)
ax.set_xlim(0,p.span_pp2.max()*1.17);ax.set_xlabel('Conditional squared-distance contribution span (pp^2)');ax.grid(axis='x',alpha=.15);ax.set_axisbelow(True);fig.tight_layout();save(fig,'Fig4_unresolved_affinity_priority')
print('Rendered four vector PDF and 300-dpi PNG scientific figures')
