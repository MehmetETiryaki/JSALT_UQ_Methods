"""Sequence perplexity = exp(mean per-token NLL)."""
# Requires: agentuq — https://github.com/deeplearning-wisc/agentuq @ 364d9a0
from __future__ import annotations

from typing import Optional

import numpy as np

from ._common import _fork_summary


def perplexity(token_logprobs) -> Optional[float]:
    s = _fork_summary(token_logprobs)
    if not s or s.get("avg_token_nll") is None:
        return None
    return float(np.exp(float(s["avg_token_nll"])))
