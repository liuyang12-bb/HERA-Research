"""Plot paired full-cohort deltas with the individual traces visible."""

from collections import defaultdict
from io import StringIO


def paired_plot(rows, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    groups = {
        "fragmentation": "H2.2 fragmentation", "competition": "H2.2 competition", "loose": "Loose CPU + RAM",
        "cpu_tight": "CPU tight", "ram_tight": "RAM tight", "mixed": "Mixed contention",
    }
    drain = defaultdict(list)
    for row in rows:
        if row["mode"] == "drain" and row["scenario"] in groups:
            drain[row["scenario"]].append(row)

    fig, axes = plt.subplots(1, 2, figsize=(9.5, 4.35), sharey=True, layout="constrained")
    for ax, metric, title in zip(axes, ("complete_mean_jct_seconds", "complete_makespan_seconds"),
                                 ("Mean job completion time", "Batch makespan"), strict=True):
        for index, name in enumerate(groups):
            for offset, row in enumerate(drain[name]):
                value = row[f"delta_{metric}"]
                if value is not None:
                    color = "#147f71" if value < -1e-9 else "#b04436" if value > 1e-9 else "#7b8291"
                    ax.scatter(value, index + (offset - (len(drain[name]) - 1) / 2) * 0.052,
                               color=color, alpha=0.88, s=20, linewidths=0)
        ax.axvline(0, color="#535968", linestyle="--", linewidth=1, zorder=0)
        ax.set_xlabel("HeraJoint - Sequential (simulated seconds)")
        ax.set_title(title, loc="left", fontsize=11)
        ax.set_yticks(range(len(groups)), list(groups.values()))
        ax.grid(axis="x", alpha=0.17)
        ax.spines[["right", "top"]].set_visible(False)
    axes[0].invert_yaxis()
    fig.suptitle("SYNTHETIC_FIXTURE · one point per paired trace", x=0.12, ha="left", fontsize=12)
    svg = StringIO()
    with matplotlib.rc_context({"svg.hashsalt": "hera-h2.3"}):
        fig.savefig(svg, format="svg", metadata={"Date": None, "Title": "HERA H2.3 paired synthetic replay"})
    plt.close(fig)
    text = "\n".join(line.rstrip() for line in svg.getvalue().splitlines()) + "\n"
    path.write_text(text, encoding="utf-8", newline="\n")
