"""Mechanism figures generated solely from the deterministic raw job archives."""
from collections import defaultdict

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.patches import Patch
from matplotlib.ticker import MaxNLocator

from experiments.hera.h3_3.run import read


CONDITIONS = {"cpu-pressure": "CPU-limited", "ram-pressure": "Host RAM-limited"}
STRATEGIES = {"hera-full": "HERA full", "hera-common": "HERA common",
              "hera-full-no-host-cost": "HERA full, host costs off",
              "rubick-common": "Rubick", "arena-common": "Arena + node fallback"}
PLAN_COLORS = {"lean-simulated": "#00796b", "published-1gpu": "#315a92", "published-2gpu": "#aa661c"}
PLAN_NAMES = {"lean-simulated": "Lean 1 GPU (synthetic)", "published-1gpu": "Published step time (1 GPU)",
              "published-2gpu": "Published step time (2 GPUs)"}
LINE_COLORS = ("#00796b", "#315a92", "#aa661c", "#7f5683", "#59666c")


def render(out):
    data = {condition: {strategy: read(out / f"deterministic_replay--{condition}--{strategy}.json")
                        for strategy in STRATEGIES} for condition in CONDITIONS}
    end = max(case["integral_observation_end_s"] for cohort in data.values() for case in cohort.values())
    plt.rcParams.update({"font.family": "DejaVu Sans", "axes.spines.top": False, "axes.spines.right": False,
                         "axes.labelcolor": "#273343", "xtick.color": "#273343", "ytick.color": "#273343"})

    fig, panels = plt.subplots(2, 5, figsize=(15.4, 7.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.08, right=.982, top=.88, bottom=.16, hspace=.28, wspace=.18)
    fig.suptitle("Execution windows under Host capacity limits", fontsize=20, x=.08, ha="left", y=.965,
                 fontweight="bold")
    for i, (condition, title) in enumerate(CONDITIONS.items()):
        for j, (strategy, label) in enumerate(STRATEGIES.items()):
            ax = panels[i, j]
            jobs = data[condition][strategy]["jobs"]
            for y, job in enumerate(jobs):
                if job["start_s"] is None:
                    ax.scatter(job["arrival_s"], y, marker="x", color="#929ba3")
                    continue
                allocation = job["allocation"]
                plan = allocation["plan"].rsplit("/", 1)[-1]
                finish = job["completion_s"] if job["completion_s"] is not None else end
                ax.barh(y, finish - job["start_s"], left=job["start_s"], height=.66, color=PLAN_COLORS[plan])
            if i == 0:
                ax.set_title(label, fontsize=10, fontweight="bold", pad=10)
            if j == 0:
                ax.set_ylabel(title, fontsize=11, fontweight="bold")
                ax.set_yticks(range(len(jobs)), [job["job_id"] for job in jobs], fontsize=8)
            ax.set_ylim(len(jobs)-.45, -.55)
            ax.set_xlim(0, end*1.025)
            ax.xaxis.set_major_locator(MaxNLocator(4, steps=[1, 2, 5, 10]))
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e0e5eb", linewidth=.9)
    used = {job["allocation"]["plan"].rsplit("/", 1)[-1] for cohort in data.values()
            for case in cohort.values() for job in case["jobs"] if job["allocation"]}
    fig.supxlabel("Simulated seconds from arrival", fontsize=11, y=.081)
    fig.legend(handles=[Patch(color=PLAN_COLORS[key], label=PLAN_NAMES[key]) for key in PLAN_COLORS if key in used],
               ncol=len(used), loc="lower center", bbox_to_anchor=(.5, .018), frameon=False, fontsize=10)
    fig.savefig(out / "pressure_timeline.png", dpi=170, facecolor="white")
    plt.close(fig)

    fig, panels = plt.subplots(1, 2, figsize=(12, 4.8), sharex=True, sharey=True)
    fig.subplots_adjust(left=.085, right=.98, top=.79, bottom=.17, wspace=.16)
    fig.suptitle("Running jobs over simulated time", fontsize=20, x=.085, ha="left", y=.957, fontweight="bold")
    peak = max(case["cohort"]["peak"]["running_jobs"] for cohort in data.values() for case in cohort.values())
    for ax, (condition, title) in zip(panels, CONDITIONS.items(), strict=True):
        traces = defaultdict(list)
        for strategy, case in data[condition].items():
            curve = tuple((row["at_s"], row["running_jobs"]) for row in case["cohort"]["occupancy_events"])
            traces[curve].append(STRATEGIES[strategy])
        for i, (curve, labels) in enumerate(traces.items()):
            x, y = zip(*curve, strict=True)
            short_labels = [label.replace("HERA full, host costs off", "Host costs off") for label in labels]
            label = ", ".join(short_labels)
            ax.step((*x, end*1.025), (*y, y[-1]), where="post", label=label, color=LINE_COLORS[i],
                    linewidth=2.4, linestyle="--" if len(labels) > 1 else "-")
        ax.set_title(title, fontsize=12, fontweight="bold", loc="left")
        ax.set_xlim(0, end*1.025)
        ax.set_ylim(0, peak+1.5)
        ax.yaxis.set_major_locator(MaxNLocator(nbins=5, integer=True))
        ax.grid(color="#e0e5eb", linewidth=.8)
        ax.legend(loc="upper right", frameon=False, fontsize=8)
        ax.set_xlabel("Simulated seconds")
    panels[0].set_ylabel("Running jobs")
    fig.savefig(out / "pressure_concurrency.png", dpi=170, facecolor="white")
    plt.close(fig)
