"""Compatibility bridge to UQ-NLG (zlin7 — Lin et al. spectral UQ)."""
from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Optional

import numpy as np

from . import _nli_cache

_PRIM = None
_NLI = None

def _candidate_roots(resolved_cfg: dict):
    secfg = (resolved_cfg.get("spectral_uq") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("UQNLG_ROOT"),
        secfg.get("uqnlg_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "UQ-NLG",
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
    """Import UQ-NLG's clustering primitives once."""
    global _PRIM
    if _PRIM is not None:
        return _PRIM
    try:
        from pipeline.clustering import SpetralClusteringFromLogits, get_affinity_mat
    except ImportError:
        tried = []
        for root in _candidate_roots(resolved_cfg or {}):
            tried.append(str(root))
            if (root / "pipeline" / "clustering.py").exists():
                sys.path.insert(0, str(root))
                break
        else:
            raise ImportError(
                "UQ-NLG not importable for spectral UQ; no pipeline/clustering.py found. "
                "Tried: " + ", ".join(tried) + ". Set UQNLG_ROOT or fix "
                "spectral_uq.uqnlg_root; clone it into third_party/ (see README)."
            )
        try:
            from pipeline.clustering import SpetralClusteringFromLogits, get_affinity_mat
        except Exception as e:
            raise ImportError(
                "Failed to import UQ-NLG pipeline.clustering "
                f"({type(e).__name__}: {e}). It top-imports matplotlib/sklearn/scipy; "
                "install the spectral extras from uq_dialogue/requirements.txt."
            ) from e
    _PRIM = {"Spectral": SpetralClusteringFromLogits, "get_affinity_mat": get_affinity_mat}
    return _PRIM

class _NLIModel:
    """Minimal DeBERTa-MNLI logits, faithful to UQ-NLG/models/nli.py._pred."""

    def __init__(self, model_name: str):
        self.device = _nli_cache.device()
        self.tok, self.model = _nli_cache.load(model_name, self.device)

    def batch_logits(self, sen1: list, sen2: list, bs: int = 64):
        import torch

        outs = []
        joined = [f"{a} [SEP] {b}" for a, b in zip(sen1, sen2)]
        with torch.no_grad():
            for st in range(0, len(joined), bs):
                enc = self.tok(joined[st:st + bs], return_tensors="pt",
                               padding=True, truncation=True).to(self.device)
                outs.append(self.model(**enc)["logits"])
        return torch.cat(outs, dim=0) if outs else torch.zeros((0, 3))

def get_nli(model_name: str, resolved_cfg: Optional[dict] = None):
    global _NLI
    if _NLI is None or _NLI[0] != model_name:
        _NLI = (model_name, _NLIModel(model_name))
    return _NLI[1]

def pairwise_nli(question: str, gens: list, model_name: str):
    """(N,N,3) NLI logits over `gens` with UQ-NLG's question-prefix convention."""
    import torch

    q = (question or "").strip()
    prefixed = [f"{q} {g}".strip() for g in gens]
    uniq, index, inv = [], {}, []
    for t in prefixed:
        if t not in index:
            index[t] = len(uniq)
            uniq.append(t)
        inv.append(index[t])

    u = len(uniq)
    mu = torch.zeros((u, u, 3))
    s1, s2, idx = [], [], []
    for i in range(u):
        for j in range(u):
            if i == j:
                mu[i, j] = torch.tensor([float("-inf"), float("-inf"), 100.0])
                continue
            s1.append(uniq[i]); s2.append(uniq[j]); idx.append((i, j))
    if idx:
        logits = get_nli(model_name).batch_logits(s1, s2).cpu()
        for k, (i, j) in enumerate(idx):
            mu[i, j] = logits[k]

    inv_t = torch.tensor(inv, dtype=torch.long)
    return mu[inv_t][:, inv_t]

def _temp(affinity_mode: str, temperature: float):
    return None if affinity_mode == "jaccard" else temperature

def eigv(sim, affinity_mode: str, temperature: float, clip: bool) -> float:
    prim = _load()
    clus = prim["Spectral"](affinity_mode=affinity_mode, eigv_threshold=None,
                            cluster=False, temperature=_temp(affinity_mode, temperature))
    ev = np.asarray(clus.get_eigvs(sim))
    return float(ev.clip(0 if clip else -1).sum())

def degree(sim, affinity_mode: str, temperature: float) -> float:
    prim = _load()
    W = prim["get_affinity_mat"](sim, affinity_mode, _temp(affinity_mode, temperature), symmetric=False)
    return float(np.mean(np.sum(1.0 - np.asarray(W), axis=1)))

def eccentricity(sim, affinity_mode: str, temperature: float, eigv_threshold: float) -> float:
    prim = _load()
    clus = prim["Spectral"](affinity_mode=affinity_mode, eigv_threshold=eigv_threshold,
                            cluster=False, temperature=_temp(affinity_mode, temperature))
    proj = np.asarray(clus.proj(sim))
    ds = np.linalg.norm(proj - proj.mean(0)[None, :], 2, axis=1)
    return float(np.linalg.norm(ds, 2))

def sim_input(question: str, gens: list, affinity_mode: str, model_name: str):
    """Build the affinity input: (N,N,3) NLI logits, or (N,N) Jaccard for 'jaccard'."""
    if affinity_mode == "jaccard":
        toks = [set((g or "").lower().split()) for g in gens]
        n = len(toks)
        w = np.eye(n, dtype=np.float32)
        for i in range(n):
            for j in range(i + 1, n):
                inter = len(toks[i] & toks[j])
                union = max(len(toks[i] | toks[j]), 1)
                w[i, j] = w[j, i] = inter / union
        return w
    return pairwise_nli(question, gens, model_name)

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    _load(resolved_cfg)
