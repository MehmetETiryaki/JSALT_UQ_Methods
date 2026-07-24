"""SAUP: sqrt(mean((W_i*U_i)^2)), from the same per-step data as TRACER."""
# Requires: agent-tracer — https://github.com/sinatayebati/agent-tracer @ dba3de2
from __future__ import annotations

from typing import Optional

from ._common import _tracer


def saup(
    steps: list,
    *,
    saup_alpha: float = 4.0,
    saup_beta: float = 5.0,
    saup_gamma: float = 0.0,   # config default 3.0, but forced to 0 (no user logprobs)
    embedding_model: str = "BAAI/bge-base-en-v1.5",
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    if not steps:
        return None
    tcfg = {"saup_alpha": saup_alpha, "saup_beta": saup_beta, "saup_gamma": saup_gamma,
            "embedding_model": embedding_model}
    _tracer.ensure_importable(resolved_cfg or {"tracer": tcfg})
    return float(_tracer.saup_score(steps, _tracer.make_saup_config(tcfg))["saup_score"])
