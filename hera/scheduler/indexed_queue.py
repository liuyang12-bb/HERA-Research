"""Event-activated workload queues with explainable linear waiting-time aging."""

from collections import defaultdict
from dataclasses import dataclass
import heapq
from itertools import count
from math import isfinite

from hera.models import Job, Unit
from hera.scheduler.frontier import OrderedFrontier


@dataclass(frozen=True, slots=True)
class QueueClass:
    catalog_id: str
    skus: frozenset[str]
    cpu_class: int | None
    ram_class: int | None


@dataclass(frozen=True, slots=True)
class QueuedJob:
    job: Job
    arrival: float
    priority: float
    family: QueueClass
    sequence: int


class IndexedJobQueue:
    """Keep blocked jobs in their own SKU classes until a relevant change."""

    def __init__(self,catalog,aging,*,forecast=False):
        self.catalog=catalog
        self.aging=aging
        self._serial=count()
        self._arrived={}
        self._pending={}
        self._forecast = OrderedFrontier() if forecast else None
        self._ready=defaultdict(list)
        self._blocked=defaultdict(list)
        self._waiting_by_sku=defaultdict(set)
        self._retry=[]
        self._parked=[]
        self._class_cache={}
        self.examined=0

    def __len__(self):
        return len(self._pending)

    @property
    def pending_ids(self):
        return tuple(self._pending)

    def iter_pending_ids(self):
        return iter(self._pending)

    def forecast_waiting(self, current, limit):
        return tuple(entry.job for entry in self._forecast.prefix(limit + 1) if entry.job.job_id != current)[:limit]

    def classification(self, job):
        key=job.workload.key
        if key not in self._class_cache:
            plans=self.catalog.for_job(job,pareto=False)
            skus=frozenset(sku for p in plans for sku in p.plan.gpu.skus)
            cpu=[r.cpu.demand(Unit.MILLICORES) for p in plans for r in p.ranks]
            ram=[r.ram.demand(Unit.RAM_BYTES) for p in plans for r in p.ranks]
            self._class_cache[key]=QueueClass(key,skus,min((v for v in cpu if v is not None),default=None),
                                            min((v for v in ram if v is not None),default=None))
        return self._class_cache[key]

    def submit_batch(self, timestamp, arrivals):
        if not isfinite(timestamp) or timestamp<0:
            raise ValueError("Invalid submission timestamp")
        arrivals=tuple(arrivals)
        ids=[job.job_id for job,_ in arrivals]
        if len(set(ids))!=len(ids) or set(ids)&self._arrived.keys():
            raise ValueError("Job IDs cannot appear twice")
        if any(not isfinite(priority) or not job.remaining_optimizer_steps for job,priority in arrivals):
            raise ValueError("Invalid queued priority or zero job work")
        for job,priority in arrivals:
            family=self.classification(job)
            entry=QueuedJob(job,timestamp,priority,family,next(self._serial))
            self._arrived[job.job_id]=entry
            self._pending[job.job_id]=entry
            # At any common time T, priority + aging*(T-arrival) orders by this fixed intercept.
            key = self._key(entry)
            heapq.heappush(self._ready[family], key)
            if self._forecast is not None:
                self._forecast.add(key[:2], job.job_id, entry)

    def _key(self,entry):
        return self.aging*entry.arrival-entry.priority,entry.sequence,entry

    def effective_priority(self,entry,now):
        return entry.priority+self.aging*max(0.,now-entry.arrival)

    def ready(self):
        return any(self._ready.values())

    @property
    def retry_ready(self):
        return bool(self._retry or self._parked)

    def scan(self):
        heads=[(heap[0][:2],family) for family,heap in self._ready.items() if heap]
        heapq.heapify(heads)
        while heads:
            _,family=heapq.heappop(heads)
            heap=self._ready[family]
            _,_,entry=heapq.heappop(heap)
            if heap:
                heapq.heappush(heads,(heap[0][:2],family))
            self.examined+=1
            yield entry

    def defer(self,entry,*,retry=False):
        if retry:
            self._retry.append(entry)
            return
        self._blocked[entry.family].append(entry)
        for sku in entry.family.skus:
            self._waiting_by_sku[sku].add(entry.family)

    def admitted(self,entry):
        self._pending.pop(entry.job.job_id)
        if self._forecast is not None:
            self._forecast.discard(entry.job.job_id)

    def _wake(self,families):
        count=0
        for family in families:
            entries=self._blocked.pop(family,())
            if not entries:
                continue
            for sku in family.skus:
                self._waiting_by_sku[sku].discard(family)
            for entry in entries:
                heapq.heappush(self._ready[family],self._key(entry))
            count+=len(entries)
        return count

    def wake_skus(self,skus):
        families=set().union(*(self._waiting_by_sku.get(sku,()) for sku in skus))
        return self._wake(families)

    def topology_changed(self):
        return self._wake(tuple(self._blocked))

    def park_window(self, entries):
        """Hold a visited slice until the ready queue's unvisited tail has had a turn."""
        self._parked.extend(entries)

    def wake_retries(self):
        if self._parked and not self.ready():
            self._retry.extend(self._parked)
            self._parked.clear()
        for entry in self._retry:
            heapq.heappush(self._ready[entry.family],self._key(entry))
        self._retry.clear()
