"""Compatibility bridge to the agentuq fork's UQ aggregation code."""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Optional

_FORK: Optional[dict] = None

def _candidate_fork_roots(resolved_cfg: dict):
    """Ordered agentuq-root candidates, most-specific first."""
    tau2cfg = (resolved_cfg.get("benchmarks") or {}).get("tau2") or {}
    cfg_dir = resolved_cfg.get("config_dir")
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("AGENTUQ_ROOT"),
        tau2cfg.get("agentuq_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "agentuq",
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

def _ensure_tau2_on_path(resolved_cfg: dict) -> None:
    """Make `tau2` importable, mirroring duq/adapters/tau2_adapter.run_tau2."""
    try:
        import tau2
        return
    except ImportError:
        pass

    tried = []
    for root_p in _candidate_fork_roots(resolved_cfg):
        src = root_p / "src"
        tried.append(str(src))
        if (src / "tau2").exists():
            sys.path.insert(0, str(src))
            import tau2
            return

    raise ImportError(
        "agentuq fork is not importable for UQ scoring; no source tree with "
        "`tau2/` was found. Tried: " + ", ".join(tried) + ". Fix it by setting "
        "AGENTUQ_ROOT, running `pip install -e <agentuq_root>`, or correcting "
        "benchmarks.tau2.agentuq_root in the run's resolved_config.yaml. The "
        "agentuq fork under third_party/ supplies the token-aggregation math "
        "these estimators reuse."
    )

def _load_fork(resolved_cfg: Optional[dict] = None) -> dict:
    """Import the fork's aggregator once and cache its callables."""
    global _FORK
    if _FORK is not None:
        return _FORK
    _ensure_tau2_on_path(resolved_cfg or {})
    try:
        from tau2.utils.uq_logprobs import (
            _update_accumulator,
            get_trajectory_uq_summary,
            reset_uq_logprobs_context,
            set_uq_logprobs_context,
        )
    except Exception as e:
        raise ImportError(
            "Failed to import tau2.utils.uq_logprobs from the agentuq fork "
            f"({type(e).__name__}: {e}). This is the code these UQ estimators reuse; "
            "run UQ scoring in the same environment used to run the benchmarks "
            "(the conda env named by $DUQ_CONDA_ENV / env/sites/<cluster>.sh, default "
            "`jsalt_dialogue`), where the fork's deps are installed."
        ) from e
    _FORK = {
        "set_ctx": set_uq_logprobs_context,
        "reset_ctx": reset_uq_logprobs_context,
        "update": _update_accumulator,
        "summary": get_trajectory_uq_summary,
    }
    return _FORK

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    """Eagerly trigger the (lazy) fork import; call from an estimator's prepare()."""
    _load_fork(resolved_cfg)

_AUARC = None

def _load_auarc(resolved_cfg: Optional[dict] = None):
    """Lazily import the fork's compute_auarc."""
    global _AUARC
    if _AUARC is not None:
        return _AUARC
    _ensure_tau2_on_path(resolved_cfg or {})
    try:
        from tau2.scripts.evaluate_uq_estimates import compute_auarc
    except Exception as e:
        raise ImportError(
            "Failed to import compute_auarc from the agentuq fork "
            f"({type(e).__name__}: {e}). AUARC reuses the paper's own metric code."
        ) from e
    _AUARC = compute_auarc
    return _AUARC

def auarc(scores, is_error, resolved_cfg: Optional[dict] = None) -> float:
    """Area under the accuracy-rejection curve, via the fork's compute_auarc."""
    fn = _load_auarc(resolved_cfg)
    rewards = [0.0 if e else 1.0 for e in is_error]
    area, _curve = fn(list(map(float, scores)), rewards, 0.5)
    return float(area) if area is not None else float("nan")

def _turns_to_fork_rows(turns) -> list[dict]:
    """Convert duq's per-turn arrays into the fork's per-token row dicts."""
    rows: list[dict] = []
    for t in turns or []:
        lps = t.get("token_logprobs")
        if lps is None:
            continue
        ents = t.get("topk_entropy")
        n = t.get("n_tokens")
        if n is None:
            n = len(lps)
        for i in range(n):
            lp = float(lps[i])
            ent = None
            if ents is not None:
                e = float(ents[i])
                if not math.isnan(e):
                    ent = e
            rows.append(
                {"chosen_logprob": lp, "chosen_prob": math.exp(lp), "topk_entropy": ent}
            )
    return rows

def fork_trajectory_summary(turns, role: str = "assistant") -> Optional[dict]:
    """Return the fork's trajectory-level summary dict for `turns`, or None."""
    fork = _load_fork()
    rows = _turns_to_fork_rows(turns)
    if not rows:
        return None
    token = fork["set_ctx"]()
    try:
        fork["update"](role, rows)
        summary = fork["summary"]()
    finally:
        fork["reset_ctx"](token)
    if not summary:
        return None
    return summary.get(role)
