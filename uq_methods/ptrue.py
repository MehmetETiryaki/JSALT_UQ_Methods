"""P(true) self-evaluation (Kadavath et al., via jlko).

Build the prompt, send it to the model for the option-token logprobs, then convert.
"""
# Requires: no external repo, prompt format is from https://github.com/jlko/semantic_uncertainty @ a8d9aa8
from __future__ import annotations

from typing import Optional

from ._common import _ptrue

# prompt builders (re-exported from the bridge)
build_ptrue_dialogue_prompt = _ptrue.build_dialogue_prompt
build_ptrue_dialogue_few_shot = _ptrue.build_dialogue_few_shot
render_ptrue_context = _ptrue.render_context


def ptrue_uncertainty(p_yes: float, p_no: Optional[float] = None,
                      *, reading: str = "raw") -> Optional[float]:
    """reading='raw': 1 - P(yes). reading='norm': 1 - P(yes)/(P(yes)+P(no))."""
    if p_yes is None:
        return None
    if reading == "raw":
        return float(1.0 - p_yes)
    if reading == "norm":
        if p_no is None or (p_yes + p_no) <= 0:
            return None
        return float(1.0 - p_yes / (p_yes + p_no))
    raise ValueError(f"reading must be 'raw' or 'norm' (got {reading!r})")


def ptrue_uncertainty_from_log_p_true(log_p_true: Optional[float]) -> Optional[float]:
    """Paper-style: uncertainty from jlko's single log P(true) read."""
    return _ptrue.uncertainty_from_log_p_true(log_p_true)
