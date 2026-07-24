"""Compatibility bridge to agent-tracer (TRACER): imports their metric functions."""
from __future__ import annotations

import importlib.util
import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_MOD = None
_EMB_MODEL = None
_EMB_CACHE: dict = {}

def _candidate_roots(resolved_cfg: dict):
    tcfg = (resolved_cfg.get("tracer") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("AGENT_TRACER_ROOT"),
        tcfg.get("agent_tracer_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "agent-tracer",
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

class _LocalEmbeddingService:
    """Drop-in for agent-tracer's Vertex EmbeddingService, backed by a local model."""

    def is_available(self) -> bool:
        return _EMB_MODEL is not None

    def get_embedding(self, text: str):
        if _EMB_MODEL is None or not text:
            return None
        hit = _EMB_CACHE.get(text)
        if hit is None:
            hit = np.asarray(_EMB_MODEL.encode(text), dtype=float)
            _EMB_CACHE[text] = hit
        return hit

def _load_embedder(model_name: str):
    global _EMB_MODEL
    if _EMB_MODEL is not None:
        return _EMB_MODEL
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as e:
        raise ImportError(
            "sentence-transformers is required for TRACER's Da/Do semantic distances "
            f"({e}). Install the TRACER extra from uq_dialogue/requirements.txt. "
            "Refusing to run without an embedder: agent-tracer would silently return "
            "0.0 distances and TRACER would collapse to entropy-only."
        ) from e
    _EMB_MODEL = SentenceTransformer(model_name)
    return _EMB_MODEL

def load(resolved_cfg: Optional[dict] = None):
    """Load agent-tracer's uncertainty module standalone + inject local embeddings."""
    global _MOD
    if _MOD is not None:
        return _MOD
    tried = []
    path = None
    for root in _candidate_roots(resolved_cfg or {}):
        p = root / "src" / "tau2" / "metrics" / "uncertainty.py"
        tried.append(str(p))
        if p.exists():
            path = p
            break
    if path is None:
        raise ImportError(
            "agent-tracer not found for TRACER scoring. Tried: " + ", ".join(tried) +
            ". Set AGENT_TRACER_ROOT or fix tracer.agent_tracer_root; clone it into "
            "third_party/ at the pinned SHA (see third_party/README.md)."
        )
    spec = importlib.util.spec_from_file_location("duq_agent_tracer_uncertainty", path)
    mod = importlib.util.module_from_spec(spec)
    sys.modules["duq_agent_tracer_uncertainty"] = mod
    spec.loader.exec_module(mod)

    tcfg = (resolved_cfg or {}).get("tracer") or {}
    _load_embedder(tcfg.get("embedding_model") or "BAAI/bge-base-en-v1.5")
    mod.EmbeddingService = _LocalEmbeddingService
    _MOD = mod
    return _MOD

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    load(resolved_cfg)

def make_config(tcfg: dict):
    """Build agent-tracer's TRACERConfig from duq's tracer config dict."""
    mod = load()
    return mod.TRACERConfig(
        alpha=float(tcfg.get("alpha", 0.0)),
        beta=float(tcfg.get("beta", 1.0)),
        gamma=float(tcfg.get("gamma", 0.0)),
        top_k_percentile=float(tcfg.get("top_k_percentile", 0.15)),
        ensemble_weight_max=float(tcfg.get("ensemble_weight_max", 0.30)),
    )

def make_saup_config(tcfg: dict):
    """TRACERConfig carrying SAUP's OWN alpha/beta/gamma."""
    mod = load()
    return mod.TRACERConfig(
        alpha=float(tcfg.get("saup_alpha", 4.0)),
        beta=float(tcfg.get("saup_beta", 5.0)),
        gamma=float(tcfg.get("saup_gamma", 3.0)),
    )

def normalized_entropy(logprobs_object) -> float:
    return float(load().calculate_normalized_entropy(logprobs_object))

def inference_gap(antecedent: str, consequent: str) -> float:
    return float(load().calculate_inference_gap(antecedent, consequent))

def hybrid_repetition(current_text: str, history: list) -> float:
    return float(load().calculate_hybrid_repetition_score(current_text, list(history)))

def tool_repetition(tool_calls, history) -> float:
    return float(load().calculate_tool_repetition(tool_calls, list(history)))

def tracer_score(step_data: list, config) -> dict:
    return load().calculate_tracer_score(step_data, config)

def saup_score(step_data: list, config) -> dict:
    return load().calculate_saup_score(step_data, config)

def embedder_available() -> bool:
    return _EMB_MODEL is not None
