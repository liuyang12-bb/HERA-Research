"""Stable event order for simultaneous simulator activity."""
from dataclasses import dataclass, field
from enum import IntEnum
from heapq import heappop, heappush
from itertools import count
from math import isfinite


class Kind(IntEnum):
    JOB_COMPLETION = 0
    RESOURCE_RELEASE = 1
    JOB_ARRIVAL = 2
    JOB_RETRY = 3
    SCHEDULING_TRIGGER = 4
    JOB_START = 5


@dataclass(order=True, frozen=True, slots=True)
class Event:
    at: float
    kind: Kind
    sequence: int
    payload: object = field(compare=False)


class EventEngine:
    def __init__(self):
        self._sequence = count()
        self._heap = []
        self.current = None

    def __bool__(self):
        return bool(self._heap)

    def push(self, at, kind, payload=None):
        if not isfinite(at) or at < 0:
            raise ValueError("Simulation times must be finite nonnegative seconds")
        if self.current and (at, kind) < (self.current.at, self.current.kind):
            raise ValueError("An event cannot reverse the simulation clock or same-time priority")
        heappush(self._heap, Event(at, kind, next(self._sequence), payload))

    def peek_time(self):
        return self._heap[0].at

    def pop(self):
        self.current = heappop(self._heap)
        return self.current
