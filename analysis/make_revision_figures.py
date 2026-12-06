"""Render the four v3.2 replacement figures from the archived result tables."""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


DPI = 600
PIXELS = {"Fig1": (6311,2211), "Fig4": (5461,2086), "FigS7": (4438,2572), "FigS8": (4744,2274)}
PRIMARY = {
    "complete_correct": "Correct error model",
    "complete_independent": "Independence assumed",
    "complete_high_correlation": "Correlation overstated",
    "complete_understated_noise": "Noise understated",
    "missing_5HT3_propagated": "Missing values propagated",
    "missing_5HT3_independent_placeholder": "Independent fixed fills",
}
DRUGS = ("asenapine","amisulpride","haloperidol")
COLORS = ("#26679b","#167769","#ad520d","#83578a","#425c74","#a34453")
POSITIONS = np.arange(len(PRIMARY))[::-1]
plt.rcParams.update({"font.family":"DejaVu Sans","font.size":10,
                     "axes.spines.top":False,"axes.spines.right":False,"axes.axisbelow":True,
                     "savefig.facecolor":"white","pdf.fonttype":42,"pdf.compression":9})


def make_axes(stem, *args, **kwargs):
    width, height = PIXELS[stem]
    # Add much less than a pixel before converting to inches to avoid backend truncation.
    return plt.subplots(*args, figsize=((width+0.01)/DPI, (height+0.01)/DPI), **kwargs)


def save(fig, out, stem):
    fig.savefig(out/(stem+".pdf"), metadata={"Creator":"Matplotlib", "CreationDate":None, "ModDate":None})
    fig.savefig(out/(stem+".png"), dpi=DPI)
    plt.close(fig)


def performance(summary, out):
    group = summary[summary.design=="archived_independent_windows"].set_index("method").loc[list(PRIMARY)]
    fig, axes = make_axes("Fig1", 1, 2)
    fig.subplots_adjust(left=.26, right=.98, top=.88, bottom=.20, wspace=.20)
    for y, row, color in zip(POSITIONS,group.itertuples(),COLORS):
        axes[0].errorbar(row.coverage*100,y,xerr=1.96*row.coverage_mcse*100,fmt="o",color=color,
                         capsize=3.3,markersize=5,zorder=3)
        axes[1].errorbar(row.interval_width_pp,y,xerr=1.96*row.interval_width_pp_mcse,fmt="o",
                         color=color,capsize=3.3,markersize=5,zorder=3)
    axes[0].set_yticks(POSITIONS,list(PRIMARY.values()))
    axes[1].set_yticks(POSITIONS,[])
    axes[0].axvline(95,ls="--",color=".35",lw=1.1)
    axes[0].set(xlim=(60,100.5),xticks=[60,70,80,90,95,100],xlabel="Coverage of 95% intervals (%)")
    axes[1].set(xlim=(6,14.05),xticks=[6,8,10,12,14],xlabel="Mean 95% interval width (pp)")
    for ax, title in zip(axes,["A  Distance-interval coverage","B  Distance-interval width"]):
        ax.set_title(title,loc="left",fontsize=11,fontweight="bold",pad=9)
        ax.set_ylim(-.55,5.55)
        ax.grid(axis="x",color=".90")
    save(fig,out,"Fig1")


def conditional(envelopes, out):
    conditions = [("archived_open","A  Open affinities"),("reviewer_limits","B  Haloperidol and\n     amisulpride limits"),
                  ("rat_5ht3","C  Add asenapine assay")]
    fig, axes = make_axes("Fig4", 1, 3, sharey=True)
    fig.subplots_adjust(left=.15,right=.985,top=.77,bottom=.23,wspace=.11)
    for ax, (tier,title) in zip(axes, conditions):
        sub=envelopes[(envelopes.overlay==tier)&(envelopes.panel=="core_8")].set_index("drug")
        for i, drug in enumerate(DRUGS):
            y=2-i
            lo,hi=sub.loc[drug,["distance_lower_pp","distance_upper_pp"]]
            ax.hlines(y,lo,hi,color=COLORS[i],lw=3.2)
            ax.plot([lo,hi],[y,y],"|",color=COLORS[i],ms=8)
            ax.text((lo+hi)/2,y+.16,f"{lo:.2f}–{hi:.2f}",ha="center",va="bottom",fontsize=8.9)
        ax.set(xlim=(0,72),xticks=[0,20,40,60],ylim=(-.36,2.56))
        ax.set_title(title,loc="left",fontsize=10.6,fontweight="bold",pad=7)
        ax.grid(axis="x",color=".9")
    axes[0].set_yticks([2,1,0],[d.capitalize() for d in DRUGS])
    fig.supxlabel("Eight-coordinate distance from olanzapine 5 mg (pp)",y=.045,fontsize=10)
    save(fig,out,"Fig4")


def reliability(calibration, out):
    methods = ["complete_correct","complete_high_correlation","complete_understated_noise",
               "missing_5HT3_independent_placeholder"]
    fig,ax=make_axes("FigS7")
    fig.subplots_adjust(left=.115,right=.55,top=.95,bottom=.17)
    ax.plot([0,1],[0,1],color=".46",ls="--",lw=1.2,label="Perfect calibration")
    for method, color, style in zip(methods, [COLORS[i] for i in (0,2,3,5)], ["o-","s--","^:","D-."]):
        sub=calibration[(calibration.design=="archived_independent_windows")&(calibration.method==method)].sort_values("bin_low")
        ax.plot(sub.mean_probability,sub.observed_frequency,style,color=color,label=PRIMARY[method],ms=4,lw=1.45)
    ax.set(aspect="equal",xlim=(-.025,1.025),ylim=(-.025,1.025),
           xlabel="Mean predicted probability",ylabel="Observed nearest-profile frequency")
    ax.grid(color=".91",lw=.8)
    ax.legend(loc="center left",bbox_to_anchor=(1.04,.52),fontsize=9,frameon=False)
    save(fig,out,"FigS7")


def contribution_spans(contributions, out):
    chosen=contributions.query("base_scenario=='published_PK_OLN5.29_AMIputamen'")
    first=chosen[(chosen.overlay=="archived_open") & (chosen.span_core8_pp2>0)].sort_values("span_core8_pp2",ascending=False)
    order=list(zip(first.drug,first.receptor))
    names=[d.capitalize()+" / "+r.replace("5HT3","5-HT3") for d,r in order]
    y=np.arange(len(names))[::-1]
    fig,axes=make_axes("FigS8",1,2)
    fig.subplots_adjust(left=.265,right=.985,top=.88,bottom=.22,wspace=.24)
    ranges=[(0,2260),(0,47)]
    for ax,tier,title,color,axis_range in zip(axes,["archived_open","rat_5ht3"],["A  Open affinities","B  With assay constraints"],
                                               [COLORS[0],COLORS[1]],ranges):
        sub=chosen[chosen.overlay==tier].set_index(["drug","receptor"])
        values=sub.loc[order,"span_core8_pp2"].to_numpy()
        ax.barh(y,values,color=color,height=.45)
        for yi,val in zip(y,values):
            offset=axis_range[1]*.023
            if val==0:
                ax.plot(0,yi,marker="o",ms=3,color=color,clip_on=False)
            ax.text(val+offset,yi,f"{val:,.2f}",va="center",fontsize=8.5)
        ax.set(xlim=axis_range,ylim=(-.48,5.48))
        ax.set_title(title,loc="left",fontsize=10.1,fontweight="bold",pad=6)
        ax.grid(axis="x",color=".9")
    axes[0].set_yticks(y,names)
    axes[0].set_xticks([0,1000,2000],["0","1,000","2,000"])
    axes[1].set_yticks(y,[])
    axes[1].set_xticks([0,10,20,30,40])
    fig.supxlabel("Squared-distance contribution span (pp²), shown on separate horizontal scales",y=.045,fontsize=9.1)
    save(fig,out,"FigS8")


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--analysis",type=Path,required=True)
    parser.add_argument("--output",type=Path,required=True)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    b=args.analysis/"benchmark_revision"/"results"
    s=args.analysis/"source_revision"/"results"
    performance(pd.read_csv(b/"benchmark_summary.csv"),args.output)
    conditional(pd.read_csv(s/"source_envelopes.csv"),args.output)
    reliability(pd.read_csv(b/"benchmark_calibration.csv"),args.output)
    contribution_spans(pd.read_csv(s/"source_contributions.csv"),args.output)


if __name__=="__main__":
    main()

