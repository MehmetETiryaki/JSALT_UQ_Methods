"""Compatibility bridge to caiqizh/multi-turn-conf (Zhang et al., ACL 2026"""
from __future__ import annotations

import ast
import importlib.util
import os
import sys
import types
from collections import namedtuple
from pathlib import Path
from typing import Optional

_MODS: dict = {}

_STASTIC_CUT = "# 文件路径"

_Logprob = namedtuple("_Logprob", ["decoded_token", "logprob", "rank"])

def _candidate_roots(resolved_cfg: dict):
    mcfg = (resolved_cfg.get("mtc") or {}) if resolved_cfg else {}
    cfg_dir = resolved_cfg.get("config_dir") if resolved_cfg else None
    base = Path(cfg_dir) if cfg_dir else Path.cwd()
    raw = [
        os.getenv("MTC_ROOT"),
        mcfg.get("mtc_root"),
        Path(__file__).resolve().parents[3] / "third_party" / "multi-turn-conf",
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

def mtc_root(resolved_cfg: Optional[dict] = None) -> Path:
    tried = []
    for root in _candidate_roots(resolved_cfg or {}):
        tried.append(str(root))
        if (root / "src" / "prompt_base.py").exists():
            return root
    raise ImportError(
        "multi-turn-conf (caiqizh) is not importable; no src/prompt_base.py found. "
        "Tried: " + ", ".join(tried) + ". Set MTC_ROOT or fix mtc.mtc_root in the "
        "run config, and clone it into third_party/ at the pinned SHA (see "
        "third_party/README.md)."
    )

def _load_file(path: Path, name: str, stubs: dict | None = None,
               register: dict | None = None):
    """Load one of their files standalone, with optional sys.modules stubs and"""
    names = list((stubs or {}).keys()) + list((register or {}).keys())
    saved = {n: sys.modules.get(n) for n in names}
    try:
        for n, m in (stubs or {}).items():
            sys.modules[n] = m
        for n, m in (register or {}).items():
            sys.modules[n] = m
        spec = importlib.util.spec_from_file_location(name, str(path))
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod
    except Exception as e:
        raise ImportError(
            f"Failed to load multi-turn-conf module from {path} "
            f"({type(e).__name__}: {e})."
        ) from e
    finally:
        for n, prev in saved.items():
            if prev is None:
                sys.modules.pop(n, None)
            else:
                sys.modules[n] = prev

def _stub(name: str, **attrs) -> types.ModuleType:
    m = types.ModuleType(name)
    for k, v in attrs.items():
        setattr(m, k, v)
    return m

def _load(resolved_cfg: Optional[dict] = None) -> dict:
    if _MODS:
        return _MODS
    src = mtc_root(resolved_cfg) / "src"

    pb = _load_file(src / "prompt_base.py", "_duq_mtc_prompt_base")

    class _NeverConstruct:
        def __init__(self, *a, **k):
            raise RuntimeError("multi-turn-conf vLLM engine must not be built in the bridge")
    dv = _load_file(
        src / "dis_vllm.py", "_duq_mtc_dis_vllm",
        stubs={
            "vllm": _stub("vllm", LLM=_NeverConstruct, SamplingParams=_NeverConstruct),
            "transformers": _stub("transformers", AutoTokenizer=_NeverConstruct),
        },
        register={"prompt_base": pb},
    )
    gen = dv.SimpleConfidenceGenerator.__new__(dv.SimpleConfidenceGenerator)

    ut = _load_file(src / "utils.py", "_duq_mtc_utils")
    ev = _load_file(src / "eval.py", "_duq_mtc_eval", register={"utils": ut})

    text = (src / "stastic.py").read_text(encoding="utf-8")
    idx = text.find(_STASTIC_CUT)
    if idx == -1:
        raise ImportError(
            f"Marker {_STASTIC_CUT!r} not found in {src/'stastic.py'}; their script "
            "layout changed at this pin — re-check it rather than reimplementing."
        )
    ns: dict = {"__name__": "_duq_mtc_stastic"}
    exec(compile(text[:idx], str(src / "stastic.py"), "exec"), ns)
    if "calculate_confidence_correlations" not in ns:
        raise ImportError("calculate_confidence_correlations not in stastic.py prefix; wrong pin?")

    tree = ast.parse(text)
    fn_node = next((n for n in ast.walk(tree)
                    if isinstance(n, ast.FunctionDef) and n.name == "calculate_info_ece"), None)
    if fn_node is None:
        raise ImportError("calculate_info_ece not found in stastic.py; wrong pin?")
    exec(compile(ast.Module(body=[fn_node], type_ignores=[]), str(src / "stastic.py"), "exec"), ns)

    pb_tree = ast.parse((src / "prompt_base.py").read_text(encoding="utf-8"))
    suff_assigns = [n for n in pb_tree.body if isinstance(n, ast.Assign)
                    and any(getattr(t, "id", None) == "SUFFICIENT_TEMPLATE" for t in n.targets)]
    if len(suff_assigns) < 2:
        raise ImportError("Expected two SUFFICIENT_TEMPLATE definitions in prompt_base.py; wrong pin?")
    yesno_ns: dict = {}
    exec(compile(ast.Module(body=[suff_assigns[0]], type_ignores=[]),
                 str(src / "prompt_base.py"), "exec"), yesno_ns)

    _MODS.update({
        "pb": pb, "dv": dv, "gen": gen, "ev": ev,
        "sufficient_yesno": yesno_ns["SUFFICIENT_TEMPLATE"],
        "corr": ns["calculate_confidence_correlations"],
        "info_ece": ns["calculate_info_ece"],
    })
    return _MODS

def ensure_importable(resolved_cfg: Optional[dict]) -> None:
    _load(resolved_cfg)

def templates(resolved_cfg: Optional[dict] = None) -> dict:
    pb = _load(resolved_cfg)["pb"]
    return {
        "vanilla": pb.VANILLA_TEMPLATE,
        "vanilla_verb": pb.VANILLA_VERB_TEMPLATE,
        "cot_verb": pb.COT_VERB_TEMPLATE,
        "ptrue": pb.PTRUE_TEMPLATE,
        "sufficient": pb.SUFFICIENT_TEMPLATE,
        "sufficient_yesno": _MODS["sufficient_yesno"],
    }

def to_rows(logprobs_content: list) -> list:
    """OpenAI chat logprobs.content -> their list-of-{key: Logprob-like} rows."""
    rows = []
    for pos in logprobs_content or []:
        row = {}
        for j, alt in enumerate(pos.get("top_logprobs") or []):
            row[j] = _Logprob(decoded_token=alt.get("token", ""),
                              logprob=float(alt.get("logprob", 0.0)), rank=j + 1)
        if not row and pos.get("token") is not None:
            row[0] = _Logprob(decoded_token=pos.get("token", ""),
                              logprob=float(pos.get("logprob", 0.0)), rank=1)
        rows.append(row)
    return rows

def to_dict_rows(logprobs_content: list) -> list:
    """Same, but their eval.py dict form ({'decoded_token','logprob'})."""
    out = []
    for pos in logprobs_content or []:
        row = {}
        for j, alt in enumerate(pos.get("top_logprobs") or []):
            row[str(j)] = {"decoded_token": alt.get("token", ""),
                           "logprob": float(alt.get("logprob", 0.0))}
        out.append(row)
    return out

def find_ab_position(text: str, rows: list):
    return _load()["gen"].find_true_false_position_id(text, rows)

def p_ab(row) -> float:
    """P(A) vs P(B) at one position (their get_p_true; 0.5 when undecidable)."""
    return float(_load()["gen"].get_p_true(row))

def p_sufficient_yesno(dict_rows: list) -> float:
    """Their eval.py get_p_sufficient: yes/no mass on the FIRST token."""
    return float(_load()["ev"].get_p_sufficient(dict_rows))

def extract_confidence(text: str) -> float:
    return float(_load()["gen"].extract_confidence(text))

def extract_answer(text: str) -> str:
    return str(_load()["gen"].extract_answer(text))

def self_consistency(target: str, answers: list) -> float:
    return float(_load()["gen"].calculate_self_consistency(target, answers))

def veracity(answers: list, gt: str) -> list:
    """Their eval.py calculate_veracity: bidirectional containment, 'T'/'F'."""
    return _load()["ev"].calculate_veracity(answers, gt)

def confidence_correlations(rounds, confidences) -> dict:
    """Their calculate_confidence_correlations (Spearman + Kendall of confidence"""
    import pandas as pd
    df = pd.DataFrame({"game_idx": list(rounds), "confidence": list(confidences)})
    return _load()["corr"](df)

def info_ece(df) -> tuple:
    """Their calculate_info_ece on a DataFrame with columns"""
    return _load()["info_ece"](df)
