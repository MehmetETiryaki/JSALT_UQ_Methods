"""LogTokU (Ma et al. 2025): per-token top-k RAW-logit evidence x aleatoric."""
# Requires: logtoku — https://github.com/MaHuanAAA/logtoku @ 7790eeb
from __future__ import annotations

from typing import Optional, Sequence

from ._common import _logtoku, _default_root


def logtoku(
    top_logits: Sequence[Sequence[float]],
    *,
    method: str = "avg_logtu",
    k: int = 2,
    rank_k: int = 25,
    logtoku_root: Optional[str] = None,
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """top_logits = one answer's per-token top-k RAW logits (NOT logprobs).
    method = avg_logtu | topk_logtu. Abstains if any token has < k logits."""
    valid = {"avg_logtu", "topk_logtu"}
    if method not in valid:
        raise ValueError(f"method must be one of {sorted(valid)} (got {method!r})")
    rcfg = resolved_cfg or {"logtoku": {"logtoku_root": logtoku_root or _default_root("logtoku")}}
    _logtoku.ensure_importable(rcfg)
    eu, au = [], []
    for row in top_logits:
        if row is None or len(row) < k:
            return None
        eu.append(_logtoku.per_token_eu(row[:k], k))
        au.append(_logtoku.per_token_au(row[:k], k))
    if not eu:
        return None
    entry = {"eu_2": eu, "au_2": au}
    return -_logtoku.rank_fun(entry, method, k=rank_k)
