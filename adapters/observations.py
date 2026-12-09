"""Timing/transition helpers that leave upstream decisions unchanged."""
from time import perf_counter_ns, process_time_ns


def measured(method, *args, **kwargs):
    wall = perf_counter_ns()
    cpu = process_time_ns()
    result = method(*args, **kwargs)
    return result, {"scheduler_wall_ns": perf_counter_ns() - wall,
                    "scheduler_cpu_ns": process_time_ns() - cpu}


def transitions(previous, current):
    """Compare consecutive allocation snapshots, including resumed allocations."""
    rows = []
    for job_id, assignment in current.items():
        old = previous.get(job_id)
        if old is None:
            labels = ["ALLOCATED_AFTER_ABSENCE"]
        else:
            labels = []
            if old["gpu_count"] != assignment["gpu_count"]:
                labels.append("SCALE_UP" if assignment["gpu_count"] > old["gpu_count"] else "SCALE_DOWN")
            if old.get("nodes") != assignment.get("nodes"):
                labels.append("NODE_SET_CHANGED")
            elif "gpu_ids" in assignment and old.get("gpu_ids") != assignment["gpu_ids"]:
                labels.append("DEVICE_SET_CHANGED")
        if labels:
            rows.append({"job_id": job_id, "events": labels, "before": old, "after": assignment})
    for job_id in previous.keys() - current.keys():
        rows.append({"job_id": job_id, "events": ["RELEASED_OR_PREEMPTED"], "before": previous[job_id]})
    return sorted(rows, key=lambda row: row["job_id"])
