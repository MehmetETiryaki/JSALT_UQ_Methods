"""Compatibility bridge to jlko/semantic_uncertainty (Farquhar et al., Nature)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import _nli_cache

_SE = None
_ENTAILMENT = None

def _candidate_roots(resolved_cfg: dict):
    """Ordered semantic_uncertainty-root candidates, most-specific first."""
    secfg = (resolved_cfg.get("semantic_entropy") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("SEMANTIC_UNCERTAINTY_ROOT"),
        secfg.get("semantic_uncertainty_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "semantic_uncertainty",
    ]
    out, seen = [], set()
    for root in raw:
        if not root:
            continue
        p = Path(root)
        if not p.is_absolute():
            p = (base / p).resolve()
        if str(p) not in seen:
            seen.add(str(p))
            out.append(p)
    return out

def _ensure_on_path(resolved_cfg: Optional[dict]) -> None:
    """Put the repo's `uncertainty` package on sys.path (idempotent)."""
    try:
        import uncertainty.uncertainty_measures.semantic_entropy
        return
    except ImportError:
        pass
    tried = []
    for root in _candidate_roots(resolved_cfg or {}):
        pkg = root / "semantic_uncertainty"
        tried.append(str(pkg))
        if (pkg / "uncertainty").exists():
            sys.path.insert(0, str(pkg))
            return
    raise ImportError(
        "semantic_uncertainty (jlko) is not importable for SE scoring; no "
        "`uncertainty/` package found. Tried: " + ", ".join(tried) + ". Set "
        "SEMANTIC_UNCERTAINTY_ROOT, or fix semantic_entropy.semantic_uncertainty_root "
        "in the run config. Clone it into third_party/ at the pinned SHA (see "
        "third_party/README.md)."
    )

def _load(resolved_cfg: Optional[dict] = None) -> dict:
    """Import the repo's SE functions once and cache them."""
    global _SE
    if _SE is not None:
        return _SE
    os.environ.setdefault("OPENAI_API_KEY", "sk-unused-deberta-path")
    _ensure_on_path(resolved_cfg)
    try:
        from uncertainty.uncertainty_measures.semantic_entropy import (
            DEVICE,
            EntailmentDeberta,
            cluster_assignment_entropy,
            get_semantic_ids,
            logsumexp_by_id,
            predictive_entropy,
            predictive_entropy_rao,
        )
    except Exception as e:
        raise ImportError(
            "Failed to import semantic entropy from third_party/semantic_uncertainty "
            f"({type(e).__name__}: {e}). It imports transformers/torch/wandb/accelerate/"
            "evaluate at module load; install the SE extras from uq_dialogue/"
            "requirements.txt in the scoring environment."
        ) from e
    _SE = {
        "EntailmentDeberta": EntailmentDeberta,
        "get_semantic_ids": get_semantic_ids,
        "cluster_assignment_entropy": cluster_assignment_entropy,
        "logsumexp_by_id": logsumexp_by_id,
        "predictive_entropy": predictive_entropy,
        "predictive_entropy_rao": predictive_entropy_rao,
        "DEVICE": DEVICE,
    }
    return _SE

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    """Trigger the lazy import up front (call from a scorer's setup)."""
    _load(resolved_cfg)

DEFAULT_DEBERTA = "microsoft/deberta-v2-xlarge-mnli"

def get_entailment(resolved_cfg: Optional[dict] = None):
    """Return the DeBERTa entailment model named by semantic_entropy.deberta_model."""
    global _ENTAILMENT
    name = ((resolved_cfg or {}).get("semantic_entropy") or {}).get("deberta_model") or DEFAULT_DEBERTA
    if _ENTAILMENT is None or _ENTAILMENT[0] != name:
        se = _load(resolved_cfg)
        obj = se["EntailmentDeberta"].__new__(se["EntailmentDeberta"])
        tok, mdl = _nli_cache.load(name, se["DEVICE"])
        obj.tokenizer, obj.model = tok, mdl
        _ENTAILMENT = (name, obj)
    return _ENTAILMENT[1]

def cluster(strings, strict_entailment: bool = False, resolved_cfg: Optional[dict] = None):
    """Cluster a list of generations into semantic-meaning ids (DeBERTa NLI)."""
    se = _load(resolved_cfg)
    model = get_entailment(resolved_cfg)
    return se["get_semantic_ids"](
        list(strings), model, strict_entailment=strict_entailment
    )

def blackbox_entropy(semantic_ids) -> float:
    """Discrete semantic entropy: entropy over cluster proportions (no logprobs)."""
    se = _load()
    return float(se["cluster_assignment_entropy"](list(semantic_ids)))

def predictive_entropy(mean_token_logliks) -> float:
    """Predictive entropy PE (Malinin & Gales 2021, joint-sequence MC total"""
    se = _load()
    return float(se["predictive_entropy"](np.asarray(mean_token_logliks, dtype=float)))

def greybox_entropy(semantic_ids, mean_token_logliks) -> float:
    """Probability-weighted (Rao) semantic entropy over the meaning clusters."""
    se = _load()
    lse = se["logsumexp_by_id"](
        list(semantic_ids), np.asarray(mean_token_logliks, dtype=float),
        agg="sum_normalized",
    )
    return float(se["predictive_entropy_rao"](np.asarray(lse, dtype=float)))
