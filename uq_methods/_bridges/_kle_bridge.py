"""Compatibility bridge to Kernel Language Entropy (Nikitin et al., NeurIPS'24)."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Optional

import numpy as np

from .._third_party import missing_repo, require

_KLE: Optional[tuple] = None

def _load(kle_root: str):
    global _KLE
    if _KLE is None:
        root = Path(kle_root)
        if not (root / "kle").is_dir():
            raise missing_repo("kernel-language-entropy", [root])
        require("torch", "scipy", "networkx", "pandas", "loguru", "wandb", "datasets", "tqdm")
        if str(root) not in sys.path:
            sys.path.insert(0, str(root))
        try:
            import kle.kernels as kernels
            import kle.core as core
        except Exception as e:
            raise ImportError(f"Failed to import the KLE repo at {root}: {e!r}") from e
        _KLE = (kernels, core)
    return _KLE

def ensure_importable(kle_root: str) -> None:
    _load(kle_root)

def _softmax(x, axis=-1):
    x = x - np.max(x, axis=axis, keepdims=True)
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)

def kle(nli_logits, kle_root: str, t: float = 0.3, weight_strategy: str = "manual",
        norm_lapl: bool = False, scale: bool = True) -> float:
    """von Neumann entropy of the heat kernel on the entailment graph."""
    import networkx as nx
    kernels, core = _load(kle_root)
    logits = np.asarray(nli_logits, dtype=np.float64)
    n = logits.shape[0]
    if n < 2:
        return 0.0
    cls = logits.argmax(-1)
    conf = _softmax(logits, -1).max(-1) if weight_strategy == "deberta" else None

    G = nx.Graph()
    G.add_nodes_from(range(n))
    for i in range(n):
        for j in range(i + 1, n):
            if weight_strategy == "deberta":
                w = float(conf[i, j] + conf[j, i])
            else:
                w = (int(cls[i, j] == 2) + int(cls[j, i] == 2)
                     + 0.5 * int(cls[i, j] == 1) + 0.5 * int(cls[j, i] == 1))
            if w > 0:
                G.add_edge(i, j, weight=float(w))

    kern = kernels.heat_kernel(G, t=t, norm_lapl=norm_lapl)
    return float(core.vn_entropy(kern, normalize=True, scale=scale))
