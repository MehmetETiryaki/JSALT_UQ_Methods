"""MATU (tiejin98): per-task uncertainty over a task's repeated runs."""
# Requires: MATU — https://github.com/tiejin98/MATU @ 3b7c137
from __future__ import annotations

from typing import Optional, Sequence

from ._common import _matu


def matu_task_uncertainty(
    logs: dict,
    *,
    roles: Sequence[str] = ("user", "assistant"),
    embedding_model: str = "Qwen/Qwen3-Embedding-0.6B",
    embedding_dim: Optional[int] = None,
    combine_mode: str = "interleave",
    normalize: bool = True,
    min_rank: int = 1,
    max_rank: int = 50,
    max_iter: int = 25,
    tol: float = 1e-6,
    seed: int = 0,
    resolved_cfg: Optional[dict] = None,
) -> dict:
    """logs: {task_key: [run, ...]}, each run = [{"role","output"}, ...] (>= 2 runs)."""
    rcfg = resolved_cfg or {"matu": {"embedding_model": embedding_model}}
    _matu.ensure_importable(rcfg)
    roles = list(roles)
    emb = _matu.embed_logs(logs, embedding_model, roles, embedding_dim)
    role_dicts = [emb[r] for r in roles if r in emb]
    if not role_dicts:
        raise ValueError(f"no embeddings produced for roles {roles}")
    out = {}
    for key in logs:
        matrices = _matu.build_matrix_list(role_dicts, key, combine_mode, normalize)
        if not matrices:
            continue
        res = _matu.task_uncertainty(matrices, min_rank=min_rank, max_rank=max_rank,
                                     max_iter=max_iter, tol=tol, seed=seed)
        out[key] = float(res["uncertainty"])
    return out
