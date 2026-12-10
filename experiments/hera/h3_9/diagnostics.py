"""Per-node time series and conditional idle-slot witnesses from raw leases."""
from collections import Counter, defaultdict

from hera.resources import ResourceKind

GPU, CPU, RAM = ResourceKind.GPU_SLOT, ResourceKind.CPU, ResourceKind.HOST_RAM


def inspect(result, snapshot, options):
    end = result["simulation_end_s"]
    limits = snapshot.capacity_limits()
    keys = {str(k): k for k in limits}
    deltas, waiting = defaultdict(Counter), defaultdict(Counter)
    deltas[0.]
    deltas[end]
    for job in result["jobs"]:
        at, start, finish = (job[k] for k in ("arrival_s", "start_s", "finish_s"))
        if at <= end:
            waiting[at][job["workload"]] += 1
            deltas[at]
        if start is None:
            continue
        waiting[start][job["workload"]] -= 1
        for key, amount in job["allocation"]["claims"].items():
            deltas[start][keys[key]] += amount
            if finish is not None:
                deltas[finish][keys[key]] -= amount
    groups = defaultdict(list)
    for kind, rows in options.items():
        for option in rows:
            groups[option.node, kind, option.plan.plan.strategy].append(option)
    groups_by_node = defaultdict(dict)
    for (node, kind, plan), rows in groups.items():
        groups_by_node[node][kind, plan] = tuple(rows)

    used, pending = Counter(), Counter()
    totals = Counter()
    events = []
    ordered = sorted(deltas)
    for i, at in enumerate(ordered):
        used.update(deltas[at])
        pending.update(waiting[at])
        if any(v < 0 or v > limits[k] for k, v in used.items()):
            raise RuntimeError("Post hoc resource state violates actual capacity")
        elapsed = ordered[i + 1] - at if i + 1 < len(ordered) else 0.
        remaining = {k: v - used[k] for k, v in limits.items()}
        per_node = {}
        for node in snapshot.nodes:
            cpu = next(k for k in remaining if k.kind == CPU and k.node_id == node.node_id)
            ram = next(k for k in remaining if k.kind == RAM and k.node_id == node.node_id)
            idle = sum(remaining[k] for k in remaining if k.kind == GPU and k.node_id == node.node_id)
            blocked, feasible = [], False
            if idle:
                for (kind, plan), menu in groups_by_node[node.node_id].items():
                    if pending[kind] <= 0:
                        continue
                    chosen = next((o for o in menu if all(c.amount <= remaining[c.key] for c in o.claims
                                                         if c.key.kind not in (CPU, RAM))), None)
                    if chosen is None:
                        continue
                    misses = {str(c.key): c.amount - remaining[c.key] for c in chosen.claims
                              if c.key.kind in (CPU, RAM) and c.amount > remaining[c.key]}
                    feasible |= not misses
                    if misses:
                        blocked.append({"workload": kind, "plan": plan, "plan_id": chosen.plan.plan.plan_id,
                                        "waiting_count": pending[kind], "deficits": misses})
            host_idle = bool(blocked) and not feasible
            totals["gpu_idle_slot_seconds"] += idle * elapsed
            totals["host_blocked_gpu_slot_seconds"] += idle * elapsed * host_idle
            if host_idle:
                has_cpu = any(any(k.startswith("CPU/") for k in w["deficits"]) for w in blocked)
                has_ram = any(any(k.startswith("HOST_RAM/") for k in w["deficits"]) for w in blocked)
                label = "either_cpu_or_ram" if has_cpu and has_ram else "cpu_only" if has_cpu else "ram_only"
                totals[f"host_blocked_{label}_slot_seconds"] += idle * elapsed
            per_node[node.node_id] = {"gpu_reserved": len(node.gpus) - idle, "gpu_idle": idle,
                                      "cpu_reserved_m": used[cpu], "cpu_remaining_m": remaining[cpu],
                                      "ram_reserved_bytes": used[ram], "ram_remaining_bytes": remaining[ram],
                                      "host_blocked_idle_gpu_slots": idle if host_idle else 0,
                                      "host_rejected_plans": blocked}
        events.append({"at_s": at, "nodes": per_node})
    if result["termination"] == "COMPLETE" and any(used.values()):
        raise RuntimeError("Completed cohort has occupied resources in the source timeline")
    return {"metrics": {k: totals[k] for k in ("gpu_idle_slot_seconds", "host_blocked_gpu_slot_seconds",
                                              "host_blocked_cpu_only_slot_seconds", "host_blocked_ram_only_slot_seconds",
                                              "host_blocked_either_cpu_or_ram_slot_seconds")},
            "node_events": events,
            "definition": "After actual starts and before next distinct event, slots witness host blockage when a waiting "
                          "plan fits GPU/VRAM at the node, but none fits its host resources. Counts are conditional on "
                          "actual placement and current waiting jobs; not causal or counterfactual idle time."}
