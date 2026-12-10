"""Draw the H3.7 figures from archived job and resource events."""
from experiments.hera.h3_3.run import read


def render(out, summaries, cfg):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    colors = {"normal": "#335e94", "cpu-lean": "#1b8068"}
    hpol = ("Static-Normal", "Static-Lean", "HERA-Adaptive")
    raws = {p: read(out / f"B-tight--{p}.json") for p in hpol}
    fig, axes = plt.subplots(1, 3, figsize=(12, 6), sharex=True, sharey=True)
    for ax, (policy, raw) in zip(axes, raws.items(), strict=True):
        for i, job in enumerate(raw["jobs"]):
            if job["completion_s"] is not None:
                ax.barh(i, job["execution_s"], left=job["start_s"], height=.63, color=colors[job["allocation"]["plan"]])
        ax.set_title(policy)
        ax.set_yticks(range(24), [f"{j['job_id']} {j['workload'][0].upper()}" for j in raw["jobs"]], fontsize=7)
        ax.grid(axis="x", alpha=.28)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.legend(handles=[Patch(color=v, label=k) for k, v in colors.items()], loc="upper center", ncol=2)
    fig.supxlabel("Simulated seconds from submission")
    fig.tight_layout(rect=(0., .04, 1., .93))
    fig.savefig(out / "timeline_cpu_tight.png", dpi=140)
    plt.close(fig)

    scenes = tuple(sorted(cfg["scenes"]))
    fig, axes = plt.subplots(2, len(scenes), figsize=(13, 5.7), sharey="row", sharex=True)
    line_colors = ("#657386", "#a5673f", "#127b67")
    for i, scene in enumerate(scenes):
        for policy, color in zip(hpol, line_colors, strict=True):
            c = read(out / f"{scene}--{policy}.json")["cohort"]
            parent = c["parent_cpu_budget_events"]
            has_gpu = c["occupancy_events"]
            axes[0, i].step([e["at_s"] for e in parent], [
                e["reserved_basis_points"] * 100 / c["parent_budget_capacity_basis_points"] for e in parent
            ], where="post", color=color, label=policy)
            axes[1, i].step([e["at_s"] for e in has_gpu], [e["gpu_count"] for e in has_gpu],
                            where="post", color=color, label=policy)
        axes[0, i].set_title(scene)
        for ax in axes[:, i]:
            ax.grid(alpha=.25)
            ax.set_axisbelow(True)
    axes[0, 0].set_ylabel("Parent CPU reserved (%)")
    axes[1, 0].set_ylabel("GPU slots held")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", ncol=3)
    fig.supxlabel("Simulated seconds from first arrival")
    fig.tight_layout(rect=(0., .04, 1., .93))
    fig.savefig(out / "resource_concurrency.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(scenes), figsize=(12, 4.8), sharex=True, sharey=True)
    policies = cfg["policy_order"]
    for ax, scene in zip(axes, scenes, strict=True):
        ax.set_title(scene)
        for i, policy in enumerate(policies):
            row = summaries.get(f"{scene}--{policy}")
            if row is None:
                ax.text(0, i, "Omitted", va="center", fontsize=8)
                continue
            v = row["mean_jct"]
            if v is not None:
                ax.barh(i, v, color="#1b8068" if policy == "HERA-Adaptive" else "#7290b2", height=.64)
            else:
                ax.text(0, i, "Incomplete", va="center", fontsize=8)
        ax.set_yticks(range(len(policies)), labels=policies, fontsize=8)
        ax.grid(axis="x", alpha=.25)
        ax.set_axisbelow(True)
    axes[0].invert_yaxis()
    fig.supxlabel("Mean JCT (simulated seconds, full cohort)")
    fig.tight_layout()
    fig.savefig(out / "mean_jct.png", dpi=140)
    plt.close(fig)

    fig, axes = plt.subplots(1, len(scenes), figsize=(12, 3.4), sharey=True)
    for ax, scene in zip(axes, scenes, strict=True):
        ax.set_title(scene)
        values = summaries[f"{scene}--HERA-Adaptive"]["by_type"]
        for i, label in enumerate(("low", "middle", "high")):
            counts = values.get(label, {}).get("plan_counts", {})
            total = sum(counts.values())
            if not total:
                continue
            normal = counts.get("normal", 0) / total
            ax.bar(i, normal, color=colors["normal"], width=.54)
            ax.bar(i, 1. - normal, bottom=normal, color=colors["cpu-lean"], width=.54)
            ax.text(i, -.075, f"n={total}", ha="center", fontsize=7)
        ax.set_xticks(range(3), labels=("Low", "Middle", "High"))
        ax.set_ylim(-.12, 1.0)
        ax.grid(axis="y", alpha=.25)
        ax.set_axisbelow(True)
    axes[0].set_ylabel("Plan choice share")
    fig.legend(handles=[Patch(color=v, label=k) for k, v in colors.items()], loc="upper center", ncol=2)
    fig.tight_layout(rect=(0., 0., 1., .89))
    fig.savefig(out / "adaptive_plan_share.png", dpi=140)
    plt.close(fig)
