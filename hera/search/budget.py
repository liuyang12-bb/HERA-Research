"""Configuration and explicit exhaustion witnesses for anytime search."""

from dataclasses import dataclass
import json
from math import isfinite
from pathlib import Path
from time import perf_counter_ns


@dataclass(frozen=True, slots=True)
class SearchConfig:
    max_plans_per_workload: int | None
    max_placements_per_plan: int | None
    max_nodes_per_candidate: int | None
    max_demands_per_evaluation: int | None
    max_candidates_per_job: int | None
    max_candidate_evaluations_per_round: int | None
    max_branches_per_plan: int | None
    max_fragmentation_alternatives_per_round: int | None
    per_job_search_budget_ms: float | None
    scheduling_round_budget_ms: float | None
    max_jobs_per_round: int | None
    cache_entries: int
    strategy: str
    exact_gpu_sets: bool
    pareto: bool
    indexed_nodes: bool
    use_feasibility_cache: bool
    cpu_cost: float
    ram_cost: float
    fragmentation_cost: float
    aging_units_per_second: float

    def __post_init__(self):
        for attr in ("max_plans_per_workload","max_placements_per_plan","max_nodes_per_candidate",
                     "max_demands_per_evaluation","max_candidates_per_job","max_candidate_evaluations_per_round",
                     "max_branches_per_plan","max_fragmentation_alternatives_per_round","max_jobs_per_round"):
            value=getattr(self,attr)
            if value is not None and (type(value) is not int or value<1):
                raise ValueError(f"{attr} must be positive or null")
        for attr in ("cpu_cost","ram_cost","fragmentation_cost","aging_units_per_second",
                     "per_job_search_budget_ms","scheduling_round_budget_ms"):
            value=getattr(self,attr)
            if value is not None and (type(value) not in (int,float) or not isfinite(value) or value<0):
                raise ValueError(f"{attr} must be finite and nonnegative")
        if min(self.cpu_cost,self.ram_cost,self.fragmentation_cost,self.aging_units_per_second)<0:
            raise ValueError("Ranking/aging weights cannot be negative")
        if type(self.cache_entries) is not int or self.cache_entries<0:
            raise ValueError("cache_entries must be a nonnegative integer")
        if self.strategy not in ("best_fit","pressure","combined"):
            raise ValueError("Unsupported ranking strategy")

    @classmethod
    def read(cls,path):
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))


class SearchBudgetManager:
    def __init__(self,config,clock=perf_counter_ns):
        self.config=config
        self.clock=clock
        self.round_started=clock()
        self.round_evaluated=0
        self.fragmentation_checked=0

    def start_job(self):
        return JobBudget(self)

    def reason(self,elapsed=False):
        cfg=self.config
        if cfg.max_candidate_evaluations_per_round is not None and self.round_evaluated>=cfg.max_candidate_evaluations_per_round:
            return "ROUND_EVALUATIONS"
        if cfg.scheduling_round_budget_ms is not None and self.clock()-self.round_started>=cfg.scheduling_round_budget_ms*1e6:
            return "ROUND_TIME"
        return None

    def fragmentation_remaining(self):
        explicit=self.config.max_demands_per_evaluation
        allowance=self.config.max_fragmentation_alternatives_per_round
        remaining=None if allowance is None else max(0,allowance-self.fragmentation_checked)
        known=[value for value in (explicit,remaining) if value is not None]
        return min(known) if known else None


class JobBudget:
    def __init__(self,manager):
        self.manager=manager
        self.started=manager.clock()
        self.evaluated=0
        self.reasons=set()

    def available(self):
        manager=self.manager
        cfg=manager.config
        reason=manager.reason()
        if reason is None and cfg.max_candidates_per_job is not None and self.evaluated>=cfg.max_candidates_per_job:
            reason="JOB_EVALUATIONS"
        if reason is None and cfg.per_job_search_budget_ms is not None and manager.clock()-self.started>=cfg.per_job_search_budget_ms*1e6:
            reason="JOB_TIME"
        if reason is not None:
            self.reasons.add(reason)
            return False
        return True

    def consume(self):
        self.evaluated+=1
        self.manager.round_evaluated+=1
