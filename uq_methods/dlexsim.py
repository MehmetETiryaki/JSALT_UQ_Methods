"""D-Lex-Sim (Fomicheva et al. 2020): 1 - mean pairwise lexical similarity."""
# Requires: no external repo (pure Python; meteor->nltk, rougel->rouge_score)
from __future__ import annotations

from itertools import combinations
from typing import Optional, Sequence

import numpy as np

from ._common import _make_lexsim


def dlexsim(gen_texts: Sequence[str], *, metric: str = "meteor") -> Optional[float]:
    """metric = meteor | jaccard | rougel. Abstains with < 2 texts."""
    texts = [t for t in gen_texts if t is not None]
    if len(texts) < 2:
        return None
    sim = _make_lexsim(metric)
    sims = [sim(a, b) for a, b in combinations(texts, 2)]
    return float(1.0 - np.mean(sims)) if sims else None
