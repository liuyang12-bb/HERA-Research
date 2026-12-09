"""Keep the H2.8 search configuration and select its time-budget semantics explicitly."""
from dataclasses import replace

from benchmark.fixture import ROOT
from hera.search.budget import SearchConfig


BUDGET_MODES = ("bounded", "deterministic_replay")
SEARCH_CONFIG = ROOT / "experiments" / "hera" / "h2_8" / "search_config.json"


def search_settings(mode):
    config = SearchConfig.read(SEARCH_CONFIG)
    if mode == "bounded":
        return config
    if mode == "deterministic_replay":
        return replace(config, per_job_search_budget_ms=None, scheduling_round_budget_ms=None)
    raise ValueError(f"Unsupported HERA budget mode: {mode}")
