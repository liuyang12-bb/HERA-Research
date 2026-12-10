"""File inputs for standalone simulation."""
from dataclasses import asdict, dataclass, field, replace
import json
from math import isfinite
from pathlib import Path

from hera.search.budget import SearchConfig


DEFAULT_SEARCH = Path(__file__).resolve().parents[1] / "hera" / "search" / "defaults.json"


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def write(path, value):
    Path(path).write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False) + "\n",
                          encoding="utf-8", newline="\n")


@dataclass(frozen=True, slots=True)
class SimulationConfig:
    policy: str = "no-fragmentation"
    budget_mode: str = "bounded"
    horizon_s: float = 3600.
    retry_s: float = 0.05
    max_idle_retries: int = 3
    diagnostics: str = "off"
    audit_limit: int = 64
    search: dict = field(default_factory=dict)
    joint: dict = field(default_factory=dict)

    def __post_init__(self):
        if self.policy not in {"no-fragmentation", "legacy", "completion-no-fragmentation", "queue-aware"}:
            raise ValueError(f"Unknown HERA policy: {self.policy}")
        if self.budget_mode not in {"bounded", "deterministic_replay"}:
            raise ValueError("Use bounded or deterministic_replay budget mode")
        if not isfinite(self.horizon_s) or not isfinite(self.retry_s) or min(self.horizon_s, self.retry_s) <= 0:
            raise ValueError("Horizon and retry delay must be finite and positive")
        if type(self.max_idle_retries) is not int or self.max_idle_retries < 0:
            raise ValueError("Retry count must be a nonnegative integer")
        if self.diagnostics not in {"off", "sampled", "full"} or type(self.audit_limit) is not int or self.audit_limit < 0:
            raise ValueError("Invalid diagnostics mode or record limit")

    def settings(self):
        config = replace(SearchConfig.read(DEFAULT_SEARCH), **self.search)
        if self.budget_mode == "deterministic_replay":
            config = replace(config, per_job_search_budget_ms=None, scheduling_round_budget_ms=None)
        return config

    def describe(self):
        return {**asdict(self), "effective_search": asdict(self.settings())}
