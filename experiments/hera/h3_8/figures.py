"""Generate CPU-only report figures exclusively from archived simulator outputs."""
import argparse
from pathlib import Path

from hera_sim.config import read


SERIES = ("HERA-queue", "HERA-local", "Arena-normal", "Arena-lean", "Rubick-normal", "Rubick-lean")
COLORS = ("#157a61", "#32689e", "#87724c", "#ce8053", "#655a8d", "#b57aae")
SCENES = ("tight24", "staggered48")


def render(root):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    charts = root / "figures"
    charts.mkdir(exist_ok=True)
    all_rows = {scene: read(root / "controlled" / scene / "summary.json") for scene in SCENES}

    fig, axes = plt.subplots(2, 2, figsize=(12, 6.3), sharey="row")
    for col, scene in enumerate(SCENES):
        for row, key in enumerate(("mean_jct_s", "p95_jct_s")):
            ax = axes[row, col]
            vals = [all_rows[scene][name][key] for name in SERIES]
            ax.bar(range(len(SERIES)), vals, color=COLORS)
            ax.set_xticks(range(len(SERIES)), labels=SERIES if row else (), rotation=24, ha="right")
            ax.set_axisbelow(True)
            ax.grid(axis="y", alpha=.3)
            if row == 0:
                ax.set_title(scene)
    axes[0, 0].set_ylabel("Mean JCT (s)")
    axes[1, 0].set_ylabel("P95 JCT (s)")
    fig.tight_layout()
    fig.savefig(charts / "jct.png", dpi=140)
    plt.close(fig)

    colors = {"normal": "#32689e", "cpu-lean": "#157a61"}
    fig, axes = plt.subplots(1, 3, figsize=(11.5, 6.2), sharex=True, sharey=True)
    for ax, name in zip(axes, ("HERA-queue", "HERA-local", "Rubick-lean"), strict=True):
        raw = read(root / "controlled" / "tight24" / f"{name}.json")
        for i, j in enumerate(raw["jobs"]):
            if j["finish_s"] is not None:
                ax.barh(i, j["execution_s"], left=j["start_s"], color=colors[j["allocation"]["plan"]], height=.64)
        ax.set_title(name)
        ax.set_yticks(range(len(raw["jobs"])), labels=[j["job_id"] for j in raw["jobs"]], fontsize=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.25)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=v, label=k) for k, v in colors.items()], loc="upper center", ncol=2)
    fig.supxlabel("Simulated seconds since first arrival")
    fig.tight_layout(rect=(0, .04, 1, .93))
    fig.savefig(charts / "timeline.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11, 7.1), sharey="row", sharex=True)
    for col, scene in enumerate(SCENES):
        axes[0, col].set_title(scene)
        for name in ("HERA-queue", "HERA-local", "Rubick-lean"):
            raw = read(root / "controlled" / scene / f"{name}.json")
            points = raw["reservation_events"]
            last = raw["simulation_end_s"]
            xs = [r["at_s"] for r in points] + [last]
            for i, key in enumerate(("GPU_SLOT", "PARENT_CPU_BUDGET", "HOST_RAM")):
                ys = [r[key] for r in points] + [points[-1][key]]
                if i:
                    ys = [y * 100 / raw["reservation_capacity"][key] for y in ys]
                ax = axes[i, col]
                ax.step(xs, ys, where="post", label=name, color=COLORS[SERIES.index(name)])
                ax.set_axisbelow(True)
                ax.grid(alpha=.23)
    for ax, label in zip(axes[:, 0], ("GPU slots held", "Parent CPU reserved (%)", "Host RAM reserved (%)"), strict=True):
        ax.set_ylabel(label)
    fig.supxlabel("Simulated seconds since first arrival")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.tight_layout(rect=(0, .04, 1, .92))
    fig.savefig(charts / "reservations.png", dpi=140)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(6.6, 4))
    for name, color in zip(SERIES[:2], COLORS[:2], strict=True):
        ax.plot([24, 48], [all_rows[s][name]["scheduler_wall_ns"] / 1e6 for s in SCENES],
                "o-", color=color, label=name)
    ax.set_xticks((24, 48), ("24 · tight", "48 · staggered"))
    ax.set_xlabel("Submitted jobs and scenario")
    ax.set_ylabel("Scheduler wall time (ms, log scale)")
    ax.set_yscale("log")
    ax.grid(axis="y", alpha=.25)
    ax.legend()
    fig.tight_layout()
    fig.savefig(charts / "scheduler_overhead.png", dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", required=True, type=Path)
    render(parser.parse_args().archive)
