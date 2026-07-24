"""Compatibility bridge to jinhaoduan/SAR (Duan et al., "Shifting Attention to"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Optional

import numpy as np

_SAR = None
_XENC: dict = {}

def _candidate_roots(resolved_cfg: dict):
    sarcfg = (resolved_cfg.get("sar") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("SAR_ROOT"),
        sarcfg.get("sar_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "SAR",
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

def _load(resolved_cfg: Optional[dict] = None) -> dict:
    """Import SAR/src/compute_uncertainty.py standalone and cache its functions."""
    global _SAR
    if _SAR is not None:
        return _SAR
    src = None
    tried = []
    for root in _candidate_roots(resolved_cfg or {}):
        cand = root / "src" / "compute_uncertainty.py"
        tried.append(str(cand))
        if cand.exists():
            src = cand
            break
    if src is None:
        raise ImportError(
            "SAR (jinhaoduan/SAR) is not importable; no src/compute_uncertainty.py "
            "found. Tried: " + ", ".join(tried) + ". Set SAR_ROOT or fix sar.sar_root "
            "in the run config, and clone it into third_party/ at the pinned SHA "
            "(see third_party/README.md)."
        )

    stub_names = ["config", "sklearn", "sklearn.metrics", "pandas"]
    saved = {n: sys.modules.get(n) for n in stub_names}
    try:
        for n in stub_names:
            m = types.ModuleType(n)
            if n == "sklearn":
                m.metrics = types.ModuleType("sklearn.metrics")
            sys.modules[n] = m
        spec = importlib.util.spec_from_file_location("_duq_sar_compute", str(src))
        mod = importlib.util.module_from_spec(spec)
        try:
            spec.loader.exec_module(mod)
        except Exception as e:
            raise ImportError(
                f"Failed to load SAR compute_uncertainty from {src} "
                f"({type(e).__name__}: {e})."
            ) from e
    finally:
        for n, prev in saved.items():
            if prev is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = prev

    for fn in ("sentence_sar", "sar", "token_sar"):
        if not hasattr(mod, fn):
            raise ImportError(f"SAR compute_uncertainty has no `{fn}`; wrong pin?")
    _SAR = {
        "sentence_sar": mod.sentence_sar,
        "sar": mod.sar,
        "token_sar": mod.token_sar,
    }
    return _SAR

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    _load(resolved_cfg)

def sentence_sar(cached_data: dict, t: float):
    return _load()["sentence_sar"](cached_data, t=t)

def sar(cached_data: dict, t: float, num_generation=None):
    return _load()["sar"](cached_data, t=t, num_generation=num_generation)

def token_sar(cached_data: dict):
    return _load()["token_sar"](cached_data)

def _cross_encoder(model_name: str):
    """Cached CrossEncoder(model_name, num_labels=1), exactly as SAR constructs it."""
    if model_name not in _XENC:
        try:
            from sentence_transformers.cross_encoder import CrossEncoder
        except ImportError as e:
            raise SystemExit(
                "SAR sentence similarity needs sentence-transformers "
                f"(CrossEncoder). Install it in the scoring env. ({e})")
        _XENC[model_name] = CrossEncoder(model_name=model_name, num_labels=1)
    return _XENC[model_name]

def sentence_similarities(texts: list, model_name: str) -> dict:
    """Replicate SAR/src/get_sentence_similarities.py for ONE question's generations."""
    model = _cross_encoder(model_name)
    n = len(texts)
    pairs = [[texts[i], texts[j]] for i in range(n) for j in range(i + 1, n)]
    sims: dict = {i: [] for i in range(n)}
    if not pairs:
        return sims
    scores = np.asarray(model.predict(pairs), dtype=float).reshape(-1)
    idx = 0
    for i in range(n):
        for j in range(i + 1, n):
            s = float(scores[idx]); idx += 1
            sims[i].append(s)
            sims[j].append(s)
    return sims

def token_importance(question: str, generated_text: str, token_strs: list,
                     model_name: str) -> "np.ndarray":
    """Replicate SAR/src/get_tokenwise_importance.py relevance for ONE generation."""
    import torch

    model = _cross_encoder(model_name)
    full = f"{question}{generated_text}"
    pairs = [[full, f"{question}{''.join(token_strs[:k] + token_strs[k + 1:])}"]
             for k in range(len(token_strs))]
    if not pairs:
        return torch.zeros(0, dtype=torch.float)
    sims = np.asarray(model.predict(pairs), dtype=float).reshape(-1)
    return torch.tensor(1.0 - sims, dtype=torch.float).reshape(-1)
