"""Compatibility bridge to MaHuanAAA/logtoku (Ma et al., "Estimating LLM"""
from __future__ import annotations

import importlib.util
import os
import sys
import types
from pathlib import Path
from typing import Optional

_METRICS = None
_RANK_FUN = None

_ONE_EVAL_CUT = "model_paths_dict"

def _candidate_roots(resolved_cfg: dict):
    lcfg = (resolved_cfg.get("logtoku") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("LOGTOKU_ROOT"),
        lcfg.get("logtoku_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "logtoku",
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

def _senu_dir(resolved_cfg: Optional[dict]) -> Path:
    tried = []
    for root in _candidate_roots(resolved_cfg or {}):
        cand = root / "SenU"
        tried.append(str(cand))
        if (cand / "metrics.py").exists():
            return cand
    raise ImportError(
        "logtoku (MaHuanAAA/logtoku) is not importable; no SenU/metrics.py found. "
        "Tried: " + ", ".join(tried) + ". Set LOGTOKU_ROOT or fix logtoku.logtoku_root "
        "in the run config, and clone it into third_party/ at the pinned SHA (see "
        "third_party/README.md)."
    )

def _load_metrics(resolved_cfg: Optional[dict] = None):
    """Import their SenU/metrics.py (get_eu / topk) standalone."""
    global _METRICS
    if _METRICS is not None:
        return _METRICS
    src = _senu_dir(resolved_cfg) / "metrics.py"
    spec = importlib.util.spec_from_file_location("_duq_logtoku_metrics", str(src))
    mod = importlib.util.module_from_spec(spec)
    try:
        spec.loader.exec_module(mod)
    except Exception as e:
        raise ImportError(
            f"Failed to load logtoku metrics from {src} ({type(e).__name__}: {e}). "
            "It needs scipy (see uq_dialogue/requirements.txt)."
        ) from e
    if not hasattr(mod, "get_eu"):
        raise ImportError(f"logtoku metrics at {src} has no `get_eu`; wrong pin?")
    _METRICS = mod
    return _METRICS

def _load_rank_fun(resolved_cfg: Optional[dict] = None):
    """Exec their one_eval.py up to (not including) its top-level analysis block."""
    global _RANK_FUN
    if _RANK_FUN is not None:
        return _RANK_FUN
    src = _senu_dir(resolved_cfg) / "one_eval.py"
    if not src.exists():
        raise ImportError(f"logtoku one_eval.py not found at {src}; wrong pin?")
    text = src.read_text(encoding="utf-8")
    idx = text.find(f"\n{_ONE_EVAL_CUT}")
    if idx == -1:
        raise ImportError(
            f"Could not find the `{_ONE_EVAL_CUT}` marker in {src}; their one_eval.py "
            "executes an analysis at import, so we truncate before it. The pin's "
            "layout changed -- re-check it rather than reimplementing rank_fun."
        )
    prefix = text[:idx]
    saved = {n: sys.modules.get(n) for n in ("sklearn", "sklearn.metrics")}
    try:
        m = types.ModuleType("sklearn")
        mm = types.ModuleType("sklearn.metrics")
        mm.roc_curve = mm.auc = lambda *a, **k: None
        m.metrics = mm
        sys.modules["sklearn"], sys.modules["sklearn.metrics"] = m, mm
        ns: dict = {"__name__": "_duq_logtoku_one_eval"}
        exec(compile(prefix, str(src), "exec"), ns)
    finally:
        for n, prev in saved.items():
            if prev is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = prev
    if "rank_fun" not in ns:
        raise ImportError(f"`rank_fun` not defined in the truncated {src}; wrong pin?")
    _RANK_FUN = ns["rank_fun"]
    return _RANK_FUN

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    _load_metrics(resolved_cfg)
    _load_rank_fun(resolved_cfg)

def per_token_eu(top_logits, k: int, resolved_cfg: Optional[dict] = None):
    """EU for one token from its RAW top-k logits (their get_eu('eu'/'eu_2'))."""
    import numpy as np
    mode = "eu_2" if k == 2 else "eu"
    fn = _load_metrics(resolved_cfg).get_eu(mode, k)
    return float(fn(np.asarray(top_logits, dtype=float)))

def per_token_au(top_logits, k: int, resolved_cfg: Optional[dict] = None):
    """AU for one token from its RAW top-k logits (their get_eu('au'/'au_2'))."""
    import numpy as np
    mode = "au_2" if k == 2 else "au"
    fn = _load_metrics(resolved_cfg).get_eu(mode, k)
    return float(fn(np.asarray(top_logits, dtype=float)))

def rank_fun(entry: dict, indicator: str, k: int = 25,
             resolved_cfg: Optional[dict] = None) -> float:
    """Their response-level aggregation over per-token values."""
    fn = _load_rank_fun(resolved_cfg)
    return float(fn(entry, indicator, k=k))
