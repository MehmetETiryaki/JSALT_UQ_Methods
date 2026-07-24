"""Semantic Entropy (Kuhn et al. 2023 / Farquhar et al. 2024), via jlko."""
# Requires: semantic_uncertainty — https://github.com/jlko/semantic_uncertainty @ a8d9aa8
from __future__ import annotations

from typing import Optional, Sequence

from ._common import Generation, _texts, _se_cfg, _se


def semantic_entropy(
    gens: Sequence[Generation],
    *,
    kind: str = "black",
    strict_entailment: bool = False,
    nli_model: str = "microsoft/deberta-v2-xlarge-mnli",
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """kind='black': cluster-assignment entropy. kind='grey': logprob-weighted (Rao)."""
    texts = _texts(gens)
    if len(texts) < 1:
        return None
    rcfg = _se_cfg(nli_model, resolved_cfg)

    # dedup before the O(n^2) NLI, then expand ids back (multiplicity preserved)
    uniq, index, inv = [], {}, []
    for t in texts:
        if t not in index:
            index[t] = len(uniq)
            uniq.append(t)
        inv.append(index[t])
    ids_u = _se.cluster(uniq, strict_entailment=strict_entailment, resolved_cfg=rcfg)
    ids = [ids_u[k] for k in inv]

    if kind == "black":
        return _se.blackbox_entropy(ids)
    if kind == "grey":
        mean_logliks = []
        for g in gens:
            ml = g.mean_loglik
            if ml is None:
                return None
            mean_logliks.append(ml)
        return _se.greybox_entropy(ids, mean_logliks)
    raise ValueError(f"kind must be 'black' or 'grey' (got {kind!r})")
