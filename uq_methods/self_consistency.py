"""Self-consistency (multi-turn-conf `sc`): 1 - exact-match frequency."""
# Requires: multi-turn-conf — https://github.com/caiqizh/multi-turn-conf @ d0f1a95
from __future__ import annotations

from typing import Optional, Sequence

from ._common import _mtc, _default_root


def self_consistency(
    reference: str,
    gen_texts: Sequence[str],
    *,
    mtc_root: Optional[str] = None,
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """confidence = freq of `reference` among `gen_texts`; uncertainty = 1 - conf."""
    ref = (reference or "").strip()
    texts = [t for t in gen_texts if t]
    if not ref or not texts:
        return None
    rcfg = resolved_cfg or {"mtc": {"mtc_root": mtc_root or _default_root("multi-turn-conf")}}
    _mtc.ensure_importable(rcfg)
    return float(1.0 - _mtc.self_consistency(ref, texts))
