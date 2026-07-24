"""Verbalized confidence (multi-turn-conf vanilla-verb / cot-verb)."""
# Requires: multi-turn-conf — https://github.com/caiqizh/multi-turn-conf @ d0f1a95
from __future__ import annotations

import re
from typing import Optional

from ._common import _mtc, _default_root


def verbalized_confidence_templates(resolved_cfg: Optional[dict] = None) -> dict:
    """VANILLA_VERB / COT_VERB templates; format with Question=<context>, Answer=<answer>."""
    rcfg = resolved_cfg or {"mtc": {"mtc_root": _default_root("multi-turn-conf")}}
    _mtc.ensure_importable(rcfg)
    return _mtc.templates(rcfg)


def parse_verbalized_confidence(response_text: str) -> Optional[float]:
    """Uncertainty = 1 - confidence. Abstains where their code would default to 0.5."""
    if not response_text or not re.search(r"\d", response_text):
        return None
    c = _mtc.extract_confidence(response_text)
    if c is None or not (0.0 <= c <= 1.0):
        return None
    return float(1.0 - c)
