"""SAR / sentSAR / tokenSAR (Duan et al. 2024)."""
# Requires: SAR — https://github.com/jinhaoduan/SAR @ d45e01b
from __future__ import annotations

from typing import Optional, Sequence

from ._common import Generation, _sar, _token_nll, _default_root


def sar(
    gens: Sequence[Generation],
    *,
    method: str = "sentsar",
    question: str = "",
    temperature: float = 0.001,
    sentence_model: str = "cross-encoder/stsb-roberta-large",
    token_model: str = "cross-encoder/stsb-roberta-large",
    resolved_cfg: Optional[dict] = None,
) -> Optional[float]:
    """method = sentsar | sar | tokensar. sar/tokensar need per-token `tokens`."""
    import torch

    valid = {"sentsar", "sar", "tokensar"}
    if method not in valid:
        raise ValueError(f"method must be one of {sorted(valid)} (got {method!r})")
    rcfg = resolved_cfg or {"sar": {"sar_root": _default_root("SAR")}}
    _sar.ensure_importable(rcfg)

    texts, seq_nlls, kept = [], [], []
    for g in gens:
        if g.text is None or g.seq_nll is None:
            continue
        texts.append(g.text)
        seq_nlls.append(g.seq_nll)
        kept.append(g)
    if len(kept) < 2:
        return None

    if method == "sentsar":
        sims = _sar.sentence_similarities(texts, sentence_model)
        cached = {"likelihoods": [{"token_wise_entropy": [torch.tensor([v]) for v in seq_nlls]}],
                  "sentence_similarities": [sims]}
        return float(_sar.sentence_sar(cached, t=temperature)[0])

    per_tok = [_token_nll(g) for g in kept]
    if any(pt is None for pt in per_tok):
        return None
    token_we = [torch.tensor(nll, dtype=torch.float) for _strs, nll in per_tok]
    importance = [_sar.token_importance(question or "", txt, strs, token_model)
                  for txt, (strs, _nll) in zip(texts, per_tok)]
    if method == "tokensar":
        cached = {"likelihoods": [{"token_wise_entropy": token_we}],
                  "token_importance": importance}
        return float(_sar.token_sar(cached)[0])
    sims = _sar.sentence_similarities(texts, sentence_model)
    cached = {"likelihoods": [{"token_wise_entropy": token_we}],
              "token_importance": importance, "sentence_similarities": [sims]}
    res = _sar.sar(cached, t=temperature, num_generation=len(token_we))
    if not res:
        raise RuntimeError(f"SAR returned no score for {len(token_we)} generations.")
    return float(res[0])
