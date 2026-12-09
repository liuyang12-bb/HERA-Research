"""Plot all main paired traces and their seed-clustered interval estimates."""

import argparse
import csv
import json
from pathlib import Path

from .metrics import BASELINES


def plot(folder):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D

    with (folder/"paired.csv").open(newline="",encoding="utf-8") as data:
        pairs = [row for row in csv.DictReader(data) if row["mode"]=="main" and row["jct_relative_pct"]]
    stats = json.loads((folder/"summary.json").read_text(encoding="utf-8"))
    conditions = {"roomy":"Roomy","cpu_tight":"CPU tight","ram_tight":"RAM tight","mixed":"CPU and RAM tight"}
    colors = {"low":"#007791","high":"#bd570e"}
    fig, axes = plt.subplots(1,2,figsize=(10.3,4.4),sharey=True,layout="constrained")
    titles = {"FastestFeasible":"vs. FastestFeasible","KneeBestFit":"vs. KneeBestFit"}
    for axis,baseline in zip(axes,BASELINES,strict=True):
        extent = [float(r["jct_relative_pct"]) for r in pairs if r["baseline"]==baseline]+[0.]
        span = max(max(extent)-min(extent),1.)
        axis.axvline(0,color="#41515b",linewidth=1)
        for index,(budget,label) in enumerate(conditions.items()):
            selected = [r for r in pairs if r["baseline"]==baseline and r["condition"]==budget]
            for i,load in enumerate(("low","high")):
                points = [float(r["jct_relative_pct"]) for r in selected if r["load"]==load]
                jitter = [(j-(len(points)-1)/2)*.010 for j in range(len(points))]
                axis.scatter(points,[index+(.17 if i else -.17)+delta for delta in jitter],
                             color=colors[load],alpha=.68,s=18,linewidths=0,zorder=2)
            point = stats["main_by_budget"][budget][baseline]["jct_relative_pct"]
            if point:
                low,high = point["interval"]
                axis.plot([low,high],[index,index],color="#172729",linewidth=1.5,zorder=3)
                axis.scatter([point["mean"]],[index],color="#172729",marker="D",s=22,zorder=4)
        axis.set_xlim(min(extent)-.045*span,max(extent)+.045*span)
        axis.set_yticks(range(len(conditions)),list(conditions.values()))
        axis.set_title(titles[baseline],loc="left",fontsize=11,fontweight="bold")
        axis.set_xlabel("Paired mean JCT change (%)")
        axis.set_axisbelow(True)
        axis.grid(axis="x",alpha=.17)
        for spine in ("top","right","left"):
            axis.spines[spine].set_visible(False)
        axis.tick_params(axis="y",length=0)
    axes[0].invert_yaxis()
    handles = [Line2D([],[],marker="o",markersize=5,color=c,linestyle="none",label=f"{load.title()} arrivals")
               for load,c in colors.items()]
    handles.append(Line2D([],[],marker="D",markersize=5,color="#172729",label="Mean and 95% seed bootstrap interval"))
    fig.legend(handles=handles,loc="outside lower center",ncol=3,frameon=False)
    fig.suptitle("HERA paired JCT change in the 2 × 2 calibrated simulation",fontsize=13,fontweight="bold")
    fig.savefig(folder/"paired_jct.png",dpi=180)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--archive",type=Path,required=True)
    cfg = p.parse_args()
    plot(cfg.archive)


if __name__=="__main__":
    main()
