"""Predictive Entropy (Malinin & Gales 2021), via jlko."""
# Requires: semantic_uncertainty — https://github.com/jlko/semantic_uncertainty @ a8d9aa8
from __future__ import annotations

from typing import Optional, Sequence

from ._common import Generation, _se


def predictive_entropy(gens: Sequence[Generation]) -> Optional[float]:
    """Mean length-normalized NLL over the sampled sequences (no clustering)."""
    logliks = [g.mean_loglik for g in gens if g.mean_loglik is not None]
    if not logliks:
        return None
    return _se.predictive_entropy(logliks)
