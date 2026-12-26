"""Spectral / eigenvalue UQ (Lin et al. 2023), via UQ-NLG."""
# Requires: UQ-NLG — https://github.com/zlin7/UQ-NLG @ ecaea91
from __future__ import annotations

from typing import Optional, Sequence

from ._common import Generation, _texts, _spectral


def spectral_uq(
    gens: Sequence[Generation],
    *,
    metric: str = "eigv",
    question: str = "",
    affinity_mode: str = "disagreement_w",
    temperature: float = 3.0,
    eigv_clip: bool = True,
    eigv_threshold: float = 0.9,
    nli_model: str = "microsoft/deberta-large-mnli",
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """metric = eigv | degree | eccentricity. Abstains with < 2 candidates."""
    texts = _texts(gens)
    if len(texts) < 2:
        return None
    _spectral.ensure_importable(resolved_cfg)  # Checking the repo before loading the model
    sim = _spectral.sim_input(question, texts, affinity_mode, nli_model)
    if metric == "eigv":
        return _spectral.eigv(sim, affinity_mode, temperature, eigv_clip)
    if metric == "degree":
        return _spectral.degree(sim, affinity_mode, temperature)
    if metric == "eccentricity":
        return _spectral.eccentricity(sim, affinity_mode, temperature, eigv_threshold)
    raise ValueError(f"metric must be eigv|degree|eccentricity (got {metric!r})")
