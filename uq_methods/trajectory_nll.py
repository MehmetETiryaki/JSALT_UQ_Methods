"""Total negative log-likelihood over the sequence (length-confounded)."""
# Requires: agentuq — https://github.com/deeplearning-wisc/agentuq @ 364d9a0
from __future__ import annotations

from typing import Optional

from ._common import _fork_summary


def trajectory_nll(token_logprobs) -> Optional[float]:
    s = _fork_summary(token_logprobs)
    return None if not s or s.get("trajectory_nll") is None else float(s["trajectory_nll"])
