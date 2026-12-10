"""Draw co-observed JCT, time, node occupancy and scheduler cost without native timing."""
from hera_sim.config import read

PRIMARY = ("HERA", "Arena-shared", "Rubick-shared")
COLORS = {"HERA": "#1b8068", "Arena-shared": "#426889", "Rubick-shared": "#a97447", "HERA-queue": "#805c99"}
FOCUS = ("A1", "C1")


def render(root, summary):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    out = root / "figures"
    out.mkdir(exist_ok=True)
    raw = {(case, policy): read(root / "controlled" / case / f"{policy}.json")
           for case in FOCUS for policy in (*PRIMARY, "HERA-queue")}

    fig, axes = plt.subplots(1, 2, figsize=(10.6, 4.1), sharey=True)
    for case, ax in zip(FOCUS, axes, strict=True):
        for policy in (*PRIMARY, "HERA-queue"):
            vals = sorted(j["jct_s"] for j in raw[case, policy]["jobs"] if j["jct_s"] is not None)
            total = len(raw[case, policy]["jobs"])
            ax.step([0] + vals, [0] + [(i + 1) / total for i in range(len(vals))], where="post",
                    color=COLORS[policy], label=policy)
        ax.set_title(case)
        ax.set_xlabel("JCT (simulated s)")
        ax.grid(alpha=.23)
    axes[0].set_ylabel("Fraction of submitted cohort")
    axes[1].legend(fontsize=8, loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "jct_cdf.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(1, 3, figsize=(11.5, 6.1), sharex=True, sharey=True)
    plan_colors = {"lean-1gpu": "#1b8068", "wide-2gpu": "#426889"}
    for ax, policy in zip(axes, PRIMARY, strict=True):
        jobs = raw["C1", policy]["jobs"]
        for i, job in enumerate(jobs):
            ax.scatter(job["arrival_s"], i, marker="|", color="#4e5156", s=13)
            if job["finish_s"] is not None:
                ax.barh(i, job["execution_s"], left=job["start_s"], height=.65,
                        color=plan_colors[job["allocation"]["plan"]])
        ax.set_title(policy)
        ax.set_yticks(range(len(jobs)), labels=[j["job_id"] for j in jobs], fontsize=7)
        ax.set_axisbelow(True)
        ax.grid(axis="x", alpha=.23)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=v, label=k) for k, v in plan_colors.items()], loc="upper center", ncol=2)
    fig.supxlabel("C1 elapsed simulated s (arrival marked on each row)")
    fig.tight_layout(rect=(0, .04, 1, .93))
    fig.savefig(out / "timeline.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(3, 2, figsize=(11.2, 7.4), sharey="row")
    for i, case in enumerate(FOCUS):
        axes[0, i].set_title(case)
        for policy in PRIMARY:
            case_result = raw[case, policy]
            points = case_result["reservation_events"]
            for j, kind in enumerate(("GPU_SLOT", "CPU", "HOST_RAM")):
                value = [row[kind] for row in points]
                if kind != "GPU_SLOT":
                    value = [100 * v / case_result["reservation_capacity"][kind] for v in value]
                axes[j, i].step([row["at_s"] for row in points], value, where="post",
                                color=COLORS[policy], label=policy)
                axes[j, i].grid(alpha=.2)
    for axis, title in zip(axes[:, 0], ("GPU slots held", "CPU reserved (%)", "Host RAM reserved (%)"), strict=True):
        axis.set_ylabel(title)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.supxlabel("Simulated seconds")
    fig.tight_layout(rect=(0, .03, 1, .93))
    fig.savefig(out / "cluster_reservations.png", dpi=145)
    plt.close(fig)

    fig, axes = plt.subplots(3, 4, figsize=(12, 7.2), sharex=True, sharey="row")
    prototype = raw["C1", "HERA"]["node_diagnostics"]["node_events"][0]["nodes"]
    for col, node in enumerate(prototype):
        axes[0, col].set_title(node)
        for policy in PRIMARY:
            points = raw["C1", policy]["node_diagnostics"]["node_events"]
            for row, (key, remaining) in enumerate((("gpu_reserved", "gpu_idle"), ("cpu_reserved_m", "cpu_remaining_m"),
                                                    ("ram_reserved_bytes", "ram_remaining_bytes"))):
                values = [e["nodes"][node] for e in points]
                yy = [100 * x[key] / (x[key] + x[remaining]) for x in values]
                axes[row, col].step([e["at_s"] for e in points], yy, where="post", color=COLORS[policy], label=policy)
                axes[row, col].set_ylim(-2, 103)
                axes[row, col].grid(alpha=.2)
    for axis, label in zip(axes[:, 0], ("GPU (%)", "CPU (%)", "Host RAM (%)"), strict=True):
        axis.set_ylabel(label)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.supxlabel("C1 simulated seconds")
    fig.tight_layout(rect=(0, .03, 1, .93))
    fig.savefig(out / "c1_nodes.png", dpi=145)
    plt.close(fig)

    cases = tuple(k for k in summary if all(p in summary[k] for p in PRIMARY))
    fig, ax = plt.subplots(figsize=(9.1, 4.8))
    width = .23
    for i, policy in enumerate(PRIMARY):
        values = [max(.001, summary[k][policy]["scheduler_wall_ns"] / 1e6) for k in cases]
        ax.bar([j + (i - 1) * width for j in range(len(cases))], values, width=width, label=policy, color=COLORS[policy])
    ax.set_xticks(range(len(cases)), [f"{k} · {summary[k]['HERA']['submitted_jobs']}" for k in cases])
    ax.set_yscale("log")
    ax.set_ylabel("Scheduler wall time (ms, log)")
    ax.set_xlabel("Frozen case and submitted jobs")
    ax.grid(axis="y", alpha=.23)
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "scheduler_overhead.png", dpi=145)
    plt.close(fig)
