"""Compatibility bridge to MATU (tiejin98) — Multi-Agent Tensor Uncertainty."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

_M = None
_EMBEDDER = None

def _candidate_roots(resolved_cfg: dict):
    mcfg = (resolved_cfg.get("matu") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("MATU_ROOT"),
        mcfg.get("matu_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "MATU",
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
    global _M
    if _M is not None:
        return _M
    tried = []
    for root in _candidate_roots(resolved_cfg or {}):
        tried.append(str(root))
        if (root / "matu" / "cp2_matu.py").exists():
            if str(root) not in sys.path:
                sys.path.insert(0, str(root))
            break
    else:
        raise ImportError(
            "MATU not importable; no matu/cp2_matu.py found. Tried: " + ", ".join(tried) +
            ". Set MATU_ROOT or fix matu.matu_root; clone it into third_party/ at the "
            "pinned SHA (see third_party/README.md)."
        )
    try:
        from matu.constants import DEFAULT_EMBEDDING_MODEL
        from matu.cp2_matu import build_matrix_list, parafac2_als
        from matu.embed_logs import embed_logs
    except Exception as e:
        raise ImportError(
            f"Failed to import MATU ({type(e).__name__}: {e}). It needs tensorly + "
            "sentence-transformers; install the MATU extras from uq_dialogue/requirements.txt."
        ) from e
    _M = {
        "embed_logs": embed_logs,
        "build_matrix_list": build_matrix_list,
        "parafac2_als": parafac2_als,
        "DEFAULT_EMBEDDING_MODEL": DEFAULT_EMBEDDING_MODEL,
    }
    return _M

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    _load(resolved_cfg)

def get_embedder(model_name: str, truncate_dim: Optional[int] = None):
    """SentenceTransformer used by MATU's embed_logs (loaded once)."""
    global _EMBEDDER
    key = (model_name, truncate_dim)
    if _EMBEDDER is None or _EMBEDDER[0] != key:
        from sentence_transformers import SentenceTransformer

        model = (SentenceTransformer(model_name, truncate_dim=truncate_dim)
                 if truncate_dim else SentenceTransformer(model_name))
        _EMBEDDER = (key, model)
    return _EMBEDDER[1]

def embed_logs(logs: dict, model_name: str, roles: list, truncate_dim: Optional[int] = None) -> dict:
    """MATU's own embedder: -> dict[role][task_key] = list of (steps x dim) run matrices."""
    m = _load()
    return m["embed_logs"](logs, get_embedder(model_name, truncate_dim), list(roles))

def build_matrix_list(embedding_dicts: list, key: str, combine_mode: str, normalize: bool):
    return _load()["build_matrix_list"](
        embedding_dicts, key, combine_mode=combine_mode, normalize=normalize
    )

def task_uncertainty(matrices: list, *, min_rank: int, max_rank: int, max_iter: int,
                     tol: float, seed: int) -> dict:
    """Replicates MATU cp2_matu.main()'s per-task rank sweep exactly."""
    m = _load()
    ranks = list(range(int(min_rank), int(max_rank) + 1))
    fit_values, losses, rel_losses = [], [], []
    for rank in ranks:
        try:
            _, fit, loss, rel = m["parafac2_als"](
                matrices, rank, max_iter=max_iter, tol=tol, seed=seed
            )
        except Exception:
            fit, loss, rel = 0.0, float("nan"), 1.0
        fit_values.append(float(fit))
        losses.append(float(loss))
        rel_losses.append(float(rel))
    return {
        "ranks": ranks,
        "fit": fit_values,
        "loss": losses,
        "relative_loss": rel_losses,
        "uncertainty": float(np.nansum(rel_losses)),
    }
