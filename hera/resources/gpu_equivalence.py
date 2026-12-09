"""Physical GPU attributes that determine substitutability in an unbound placement."""
from dataclasses import dataclass

from hera.models import Unit


@dataclass(frozen=True, slots=True)
class GPUClass:
    sku: str
    vram_bytes: int
    numa_id: str | None
    pcie_link_id: str | None


def gpu_class(device):
    capacity = device.vram_capacity.supply(Unit.VRAM_BYTES)
    if device.sku is None or capacity is None:
        return None
    return GPUClass(device.sku, capacity, device.numa_id, device.pcie_link_id)


def gpu_shape(device):
    known = gpu_class(device)
    return device.gpu_id if known is None else known
