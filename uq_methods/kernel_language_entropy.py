"""Kernel Language Entropy (Nikitin et al. 2024)."""
# Requires: kernel-language-entropy https://github.com/AlexanderVNikitin/kernel-language-entropy @ 1729093
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from ._common import Generation, _texts, _spectral, _kle, _default_root


def kernel_language_entropy(
    gens: Sequence[Generation],
    *,
    t: float = 0.3,
    weight_strategy: str = "manual",
    norm_lapl: bool = False,
    scale: bool = True,
    nli_model: str = "microsoft/deberta-large-mnli",
    kle_root: Optional[str] = None,
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """von Neumann entropy of exp(-tL) on the entailment graph. Abstains with < 2."""
    texts = _texts(gens)
    if len(texts) < 2:
        return None
    root = kle_root or _default_root("kernel-language-entropy")
    _kle.ensure_importable(root)  # Checking the repo before loading the model
    sim = _spectral.pairwise_nli("", texts, nli_model)   # RAW gens, no question prefix
    return _kle.kle(np.asarray(sim), root, t=t, weight_strategy=weight_strategy,
                    norm_lapl=norm_lapl, scale=scale)
