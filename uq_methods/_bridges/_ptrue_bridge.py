"""Compatibility bridge to P(true) (Kadavath et al.) via jlko/semantic_uncertainty."""
from __future__ import annotations

import math
from typing import Optional

from ._semantic_entropy_bridge import _load

_PT = None

def load(resolved_cfg: Optional[dict] = None):
    """Import their p_true module (reusing the semantic_uncertainty path resolution)."""
    global _PT
    if _PT is not None:
        return _PT
    _load(resolved_cfg)
    try:
        from uncertainty.uncertainty_measures.p_true import calculate_p_true
    except Exception as e:
        raise ImportError(
            "Failed to import p_true from third_party/semantic_uncertainty "
            f"({type(e).__name__}: {e}). Install the SE extras from "
            "uq_dialogue/requirements.txt."
        ) from e
    _PT = {"calculate_p_true": calculate_p_true}
    return _PT

class CompletionPTrueModel:
    """Duck-typed stand-in for their HuggingfaceModel, exposing only get_p_true."""

    def __init__(self, router, role: str = "assistant", answer_token: str = " A"):
        self.router = router
        self.role = role
        self.answer_token = answer_token
        self.n_bad_token = 0

    def get_p_true(self, input_data: str) -> Optional[float]:
        """Their contract: log P(answer_token | prompt)."""
        return self.get_p_true_for(input_data, self.answer_token)

    def get_p_true_for(self, input_data: str, token: str) -> Optional[float]:
        """Same teacher-forced read for an arbitrary option token (A or B)."""
        prompt = input_data + token
        resp = self.router.complete(self.role, prompt, max_tokens=0, echo=True, logprobs=1)
        ch = (resp.get("choices") or [{}])[0]
        lp = ch.get("logprobs") or {}
        toks = lp.get("tokens") or []
        tlp = lp.get("token_logprobs") or []
        if not tlp or tlp[-1] is None:
            return None
        if toks and token.strip() not in str(toks[-1]):
            self.n_bad_token += 1
            return None
        return float(tlp[-1])

def calculate_p_true(model, question: str, most_probable_answer: str,
                     brainstormed_answers: list, few_shot_prompt: str,
                     hint: bool = False, resolved_cfg: Optional[dict] = None):
    """Their calculate_p_true, unchanged (prompt_style='paper')."""
    fn = load(resolved_cfg)["calculate_p_true"]
    return fn(model, question, most_probable_answer, list(brainstormed_answers),
              few_shot_prompt, hint=hint)

_QUESTION = ("Is the possible output correct and appropriate as the next turn of this "
             "conversation?")

def render_context(messages: list, max_turns: Optional[int] = None) -> str:
    """Role-tagged conversation text — what the agent conditioned on."""
    msgs = messages[-max_turns:] if max_turns else messages
    lines = []
    for m in msgs:
        role = (m.get("role") or "").lower()
        text = (m.get("content") or "").strip()
        for tc in m.get("tool_calls") or []:
            name = tc.get("name") if "name" in tc else (tc.get("function") or {}).get("name")
            args = tc.get("arguments") if "arguments" in tc else (tc.get("function") or {}).get("arguments")
            text = (text + " " if text else "") + f"[tool_call {name}({args})]"
        if not text:
            continue
        tag = {"user": "User", "assistant": "Assistant", "tool": "Tool",
               "system": "System"}.get(role, role.capitalize() or "Turn")
        lines.append(f"{tag}: {text}")
    return "\n".join(lines)

def build_dialogue_prompt(context: str, candidate: str, brainstormed: list,
                          few_shot_prompt: str = "") -> str:
    prompt = (few_shot_prompt + "\n") if few_shot_prompt else ""
    prompt += "Conversation:\n" + context + "\n"
    prompt += "\nBrainstormed outputs:\n"
    for b in list(brainstormed) + [candidate]:
        prompt += str(b).strip() + "\n"
    prompt += "Possible output: " + str(candidate).strip() + "\n"
    prompt += _QUESTION + "\n"
    prompt += "A) Yes\n"
    prompt += "B) No\n"
    prompt += "Answer:"
    return prompt

def build_dialogue_few_shot(demos: list) -> str:
    """Few-shot prefix in the dialogue format; the trailing A/B is the demo's LABEL."""
    parts = []
    for d in demos:
        parts.append("\n")
        parts.append(build_dialogue_prompt(d["context"], d["answer"], d.get("brainstormed") or []))
        parts.append(" A" if d["is_correct"] else " B")
        parts.append("\n")
    return "".join(parts)

def uncertainty_from_log_p_true(log_p: Optional[float]) -> Optional[float]:
    """1 - P(true) — their `p_false_fixed`. Higher == more uncertain."""
    if log_p is None:
        return None
    return float(1.0 - math.exp(log_p))

def read_binary(model, prompt: str, tok_yes: str = " A", tok_no: str = " B") -> dict:
    """Read both option tokens' logprobs."""
    a = model.get_p_true_for(prompt, tok_yes)
    b = model.get_p_true_for(prompt, tok_no)
    if a is None or b is None:
        return {"log_p_yes": a, "log_p_no": b, "ab_mass": None, "raw": None, "norm": None}
    p_a, p_b = math.exp(a), math.exp(b)
    mass = p_a + p_b
    return {
        "log_p_yes": a,
        "log_p_no": b,
        "ab_mass": float(mass),
        "raw": float(1.0 - p_a),
        "norm": float(1.0 - (p_a / mass)) if mass > 0 else None,
    }

def build_few_shot_prompt(demos: list, hint: bool = False) -> str:
    """Few-shot prefix in the EXACT block format of their construct_few_shot_prompt."""
    parts: list[str] = []
    for d in demos:
        parts.append("\n")
        parts.append("Question: " + d["question"])
        parts.append("\nBrainstormed Answers: ")
        for a in list(d.get("brainstormed") or []) + [d["answer"]]:
            parts.append(str(a).strip() + "\n")
        parts.append("Possible answer: " + str(d["answer"]) + "\n")
        if not hint:
            parts.append("Is the possible answer:\n")
            parts.append("A) True\n")
            parts.append("B) False\n")
            parts.append("The possible answer is:")
        else:
            parts.append("Do the brainstormed answers match the possible answer? "
                         "Respond with A if they do, if they do not respond with B. Answer:")
        parts.append(" A" if d["is_correct"] else " B")
    return "".join(parts)
