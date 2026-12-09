"""Render selected raw timelines without invoking a scheduler."""
from experiments.hera.h3_3.run import read


def render(out, results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    keys = ("two_slots--1.00--Arena-normal-view", "two_slots--1.00--HERA",
            "two_slots--1.10--HERA", "two_slots--1.25--HERA")
    if any(key not in results for key in keys):
        raise ValueError("Missing frozen timeline input")
    palette = {"normal": "#34639e", "cpu-lean": "#17856e"}
    fig, axes = plt.subplots(2, 2, figsize=(10, 6.6), sharex=True, sharey=True)
    for key, axis in zip(keys, axes.flat, strict=True):
        raw = read(out / f"{key}.json")
        for i, job in enumerate(raw["jobs"]):
            if job["completion_s"] is not None:
                axis.barh(i, job["execution_s"], left=job["start_s"], height=.65,
                          color=palette[job["allocation"]["plan"]])
        axis.set_title(f"{raw['policy_view']}   γ = {raw['gamma']:.2f}")
        axis.set_yticks(range(12), [job["job_id"] for job in raw["jobs"]], fontsize=7)
        axis.set_axisbelow(True)
        axis.grid(axis="x", color="#ddd")
    axes[0, 0].invert_yaxis()
    fig.supxlabel("Simulated seconds from submission")
    fig.legend(handles=[Patch(color=color, label=name) for name, color in palette.items()], loc="upper center", ncol=2)
    fig.tight_layout(rect=(0, .02, 1, .93))
    fig.savefig(out / "timeline.png", dpi=140)
    plt.close(fig)
