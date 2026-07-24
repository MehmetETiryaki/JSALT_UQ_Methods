"""TRACER (agent-tracer). `steps` = per-step dicts {ui, da, do_agent, do_user}."""
# Requires: agent-tracer — https://github.com/sinatayebati/agent-tracer @ dba3de2
from __future__ import annotations

from typing import Optional

from ._common import _tracer

# helpers to build per-step dicts from your own trajectory
tracer_normalized_entropy = _tracer.normalized_entropy   # U_i
tracer_inference_gap = _tracer.inference_gap             # Do: action->observation gap
tracer_hybrid_repetition = _tracer.hybrid_repetition     # Da: text repetition
tracer_tool_repetition = _tracer.tool_repetition         # Da: tool-call repetition


def tracer(
    steps: list,
    *,
    alpha: float = 0.0,
    beta: float = 1.0,
    gamma: float = 0.0,
    top_k_percentile: float = 0.15,
    ensemble_weight_max: float = 0.30,
    embedding_model: str = "BAAI/bge-base-en-v1.5",
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    if not steps:
        return None
    tcfg = {"alpha": alpha, "beta": beta, "gamma": gamma,
            "top_k_percentile": top_k_percentile, "ensemble_weight_max": ensemble_weight_max,
            "embedding_model": embedding_model}
    _tracer.ensure_importable(resolved_cfg or {"tracer": tcfg})
    return float(_tracer.tracer_score(steps, _tracer.make_config(tcfg))["tracer_score"])
