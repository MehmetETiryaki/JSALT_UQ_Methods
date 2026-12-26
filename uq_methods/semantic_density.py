"""Semantic Density (Qiu & Miikkulainen 2024): uncertainty = 1 - SD."""
# Requires: no external repo, only torch and transformers for the NLI model
# Follows https://github.com/cognizant-ai-labs/semantic-density-paper (non-commercial license)
from __future__ import annotations

from typing import Optional, Sequence

from ._common import Generation, _spectral, _softmax_rows


def semantic_density(
    gens: Sequence[Generation],
    reference: str,
    *,
    question: str = "",
    nli_model: str = "microsoft/deberta-large-mnli",
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """reference = the answer being scored; gens = alternatives weighted by p_i."""
    ref = (reference or "").strip()
    if not ref:
        return None
    hyps, seen = [], set()
    for g in gens:
        p = g.prob
        if not g.text or p is None or g.text in seen:
            continue
        seen.add(g.text)
        hyps.append((g.text, p))
    if not hyps:
        return None
    nli = _spectral.get_nli(nli_model)
    q = (question or "").strip()
    s1 = [f"{q} {h}".strip() for h, _ in hyps]
    s2 = [f"{q} {ref}".strip()] * len(hyps)
    fwd = _softmax_rows(nli.batch_logits(s1, s2).cpu())   # (H,3): [contra, neutral, entail]
    rev = _softmax_rows(nli.batch_logits(s2, s1).cpu())
    num = den = 0.0
    for i, (_h, p) in enumerate(hyps):
        dist_f = fwd[i, 0] + 0.5 * fwd[i, 1]
        dist_r = rev[i, 0] + 0.5 * rev[i, 1]
        num += 0.5 * (1.0 - dist_f) * p + 0.5 * (1.0 - dist_r) * p
        den += p
    if den <= 0:
        return None
    return float(1.0 - num / den)
