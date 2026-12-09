"""Validate the native accounting snapshots before integrating GPU exposure."""


def gpu_ratio(rounds, end_s, capacity):
    value = 0.0
    last = 0.0
    previous_count = 0
    for row in rounds:
        at = row["at_s"]
        if not last <= at <= end_s:
            raise ValueError("Unordered GPU allocation history")
        value += (at - last) * previous_count
        last = at
        previous_count = validate_allocation(row["allocations"], capacity)
    return (value + (end_s - last) * previous_count) / (end_s * capacity) if end_s else None


def validate_allocation(allocations, capacity):
    devices = [gpu for allocation in allocations.values() for gpu in allocation.get("gpu_ids", ())]
    count = sum(allocation["gpu_count"] for allocation in allocations.values())
    if len(devices) != len(set(devices)) or count < len(devices) or count > capacity:
        raise ValueError("Native GPU allocation exceeds inventory or duplicates a device")
    return count
