"""P(sufficient) / MTC confidence (multi-turn-conf). Returns confidence; use 1 - conf."""
# Requires: multi-turn-conf — https://github.com/caiqizh/multi-turn-conf @ d0f1a95
from __future__ import annotations

from typing import Optional

from ._common import _mtc, _default_root


def psuff_ab_from_text(text: str, logprobs_content: list,
                       *, resolved_cfg: Optional[dict] = None) -> Optional[float]:
    """A/B variant: locate the A/B position in `text`, read P(A)/(P(A)+P(B))."""
    rcfg = resolved_cfg or {"mtc": {"mtc_root": _default_root("multi-turn-conf")}}
    _mtc.ensure_importable(rcfg)
    rows = _mtc.to_rows(logprobs_content)
    if not rows:
        return None
    pos = _mtc.find_ab_position(text, rows)
    return None if pos is None else _mtc.p_ab(rows[pos])


def psuff_yesno_from_logprob_content(logprobs_content: list,
                                     *, resolved_cfg: Optional[dict] = None) -> Optional[float]:
    """yes/no variant: read the yes/no first-token distribution."""
    rcfg = resolved_cfg or {"mtc": {"mtc_root": _default_root("multi-turn-conf")}}
    _mtc.ensure_importable(rcfg)
    drows = _mtc.to_dict_rows(logprobs_content)
    return _mtc.p_sufficient_yesno(drows) if drows else None
