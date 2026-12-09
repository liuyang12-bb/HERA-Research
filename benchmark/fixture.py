"""Read the fixed small envelope and construct independently sourced projections."""
from pathlib import Path
import json

from benchmark.cluster import Cluster, Node
from benchmark.evidence import Evidence, Field, SYSTEMS, unknown
from benchmark.workload import Job, Projection

ROOT = Path(__file__).parent.parent
DEFAULT_CONFIG = ROOT / "benchmark" / "small.json"
GIB = 2**30


def load(path=DEFAULT_CONFIG):
    config = json.loads(path.read_text(encoding="utf-8"))
    if config["schema_version"] != 1:
        raise ValueError("Unsupported benchmark fixture version")
    src = f"benchmark/{path.name}"

    def fixture(value, unit, support=SYSTEMS):
        return Field(value, unit, src, Evidence.SYNTHETIC_FIXTURE, support)

    def profile(value, unit, source, system):
        return Field(value, unit, source, Evidence.PUBLIC_PROFILE, (system,))

    spec = config["cluster"]
    nodes = tuple(Node(fixture(f"n{i}", "id"), fixture(spec["gpu_sku"], "sku"),
                       fixture(spec["cards_per_node"], "gpu"),
                       fixture(spec["cpu_millicores_per_node"], "millicores", ("hera",)),
                       fixture(spec["host_ram_gib_per_node"] * GIB, "bytes", ("hera",)),
                       unknown("topology", "fixture lacks NUMA tiers"),
                       unknown("bytes/s", "fixture has no scoped PCIe capacity"),
                       unknown("bytes/s", "fixture has no scoped inter-node links"))
                  for i in range(spec["nodes"]))
    trace = []
    entries = zip(config["jobs"], config["arrivals_s"], strict=True)
    for i, ((kind, steps), arrival) in enumerate(entries):
        if type(steps) is not int or steps <= 0 or arrival < 0:
            raise ValueError("Training steps must be positive and arrivals nonnegative")
        projections = {}
        for system in ("arena", "sia", "gavel"):
            cfg = config["projections"][system]
            desc = cfg.get("model", cfg.get(kind))
            batch = cfg["batch"] if system != "gavel" else int(desc.removesuffix(")").split()[-1])
            work_unit = "native iteration" if system == "arena" else "training step"
            bound = (system,)
            projections[f"{system}/native"] = Projection(
                profile(desc, "model", cfg["performance"], system),
                profile(f"{system}:{desc}:batch{batch}", "id", cfg["performance"], system),
                fixture(batch, "target samples" if system == "sia" else "samples/step", bound),
                unknown("optimizer step", "Sia uses native epoch/progress thresholds", bound)
                if system == "sia" else fixture(steps, work_unit, bound),
                fixture(cfg.get("min_gpus", 1), "gpu", bound),
                unknown("millicores", "no native CPU quota in this projection"),
                unknown("bytes", "no native host RAM demand in this projection"),
                unknown("plan id", "native allocator has no equivalent HERA plan ID", bound),
                profile(cfg["performance"], "profile key", cfg["performance"], system),
            )
        common = config["projections"]["common"]
        for system in ("gavel", "hera"):
            bound = ("gavel", "hera")
            name = config["projections"]["gavel"][kind]
            projections[f"{system}/common"] = Projection(
                fixture(name, "model", bound), fixture(f"synthetic/common/v1/{kind}", "id", bound),
                fixture(common["batch"], "samples/step", bound),
                fixture(steps, "optimizer step", bound), fixture(common["chosen_gpu_count"], "gpu", bound),
                fixture(common["cpu_millicores"], "millicores", ("hera",)),
                fixture(common["host_ram_gib"] * GIB, "bytes", ("hera",)),
                fixture(f"synthetic-v1/{kind}/v100/one-gpu", "plan id", bound),
                fixture(common[f"{kind}_steps_s"], "optimizer step/s", bound),
            )
        trace.append(Job(fixture(f"j{i:02}", "id"), fixture(arrival, "s"), projections))
    if any(a.arrival_time.value > b.arrival_time.value for a, b in zip(trace, trace[1:])):
        raise ValueError("Trace must have nondecreasing arrivals")
    return config, Cluster(nodes), tuple(trace)
