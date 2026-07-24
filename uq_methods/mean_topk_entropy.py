"""Mean truncated top-k Shannon entropy per token (agentuq fork)."""
# Requires: agentuq — https://github.com/deeplearning-wisc/agentuq @ 364d9a0
from __future__ import annotations

from typing import Optional

import numpy as np

from ._common import _fork_summary


def mean_topk_entropy(token_logprobs, topk_entropy) -> Optional[float]:
    """Needs per-token top-k entropy; abstains if missing or all-NaN."""
    ent = None if topk_entropy is None else np.asarray(topk_entropy, dtype=float)
    if ent is None or ent.size == 0 or np.all(np.isnan(ent)):
        return None
    s = _fork_summary(token_logprobs, topk_entropy=ent)
    return None if not s or s.get("mean_topk_entropy") is None else float(s["mean_topk_entropy"])
