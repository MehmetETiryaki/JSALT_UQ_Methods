"""Minimum chosen-token probability, negated (higher == more uncertain)."""
# Requires: agentuq — https://github.com/deeplearning-wisc/agentuq @ 364d9a0
from __future__ import annotations

from typing import Optional

from ._common import _fork_summary


def min_chosen_prob(token_logprobs) -> Optional[float]:
    s = _fork_summary(token_logprobs)
    return None if not s or s.get("min_chosen_prob") is None else -float(s["min_chosen_prob"])
