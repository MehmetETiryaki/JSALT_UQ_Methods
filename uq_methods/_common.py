"""Shared plumbing: the Generation unit and vendored bridge handles.

Convention for every method: higher score == more uncertain; return None to abstain.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

# Bridge handles — the only place the papers' math is reached. These are vendored
# copies (uq_methods/_bridges/), so no duq install is needed. Each bridge finds its
# upstream repo via an env var or a default path; import is cheap (heavy repo load is
# deferred to first use).
from ._bridges import _agentuq_bridge as _agentuq
from ._bridges import _semantic_entropy_bridge as _se
from ._bridges import _spectral_bridge as _spectral
from ._bridges import _kle_bridge as _kle
from ._bridges import _sar_bridge as _sar
from ._bridges import _mtc_bridge as _mtc
from ._bridges import _ptrue_bridge as _ptrue
from ._bridges import _logtoku_bridge as _logtoku
from ._bridges import _tracer_bridge as _tracer
from ._bridges import _matu_bridge as _matu


@dataclass
class Generation:
    """One sampled candidate answer for a single query."""
    text: str
    seq_logprob_sum: Optional[float] = None   # sum of chosen-token logprobs = log P(y)
    n_tokens: Optional[int] = None
    tokens: Optional[Sequence] = None          # per-token (token_str, logprob) pairs

    @property
    def mean_loglik(self) -> Optional[float]:
        if self.seq_logprob_sum is None or not self.n_tokens:
            return None
        return self.seq_logprob_sum / self.n_tokens

    @property
    def prob(self) -> Optional[float]:
        ml = self.mean_loglik
        return None if ml is None else math.exp(ml)

    @property
    def seq_nll(self) -> Optional[float]:
        return None if self.seq_logprob_sum is None else -float(self.seq_logprob_sum)


def _texts(gens):
    return [g.text if g.text is not None else "" for g in gens]


def _default_root(name: str) -> str:
    """In-tree fallback: <umbrella>/third_party/<name>. In a fresh checkout, set the
    repo's env var (see README) or pass the root argument (e.g. kle_root=)."""
    return str(Path(__file__).resolve().parents[2] / "third_party" / name)


def _se_cfg(nli_model, resolved_cfg):
    if resolved_cfg is not None:
        return resolved_cfg
    return {"semantic_entropy": {"deberta_model": nli_model,
                                 "semantic_uncertainty_root": _default_root("semantic_uncertainty")}}


def _softmax_rows(logits) -> np.ndarray:
    x = np.asarray(logits, dtype=float)
    x = x - x.max(axis=1, keepdims=True)
    e = np.exp(x)
    return e / e.sum(axis=1, keepdims=True)


def _token_nll(g):
    """(token_strs, nll_list) from a generation's per-token (token, logprob), or None."""
    if not g.tokens:
        return None
    strs, nll = [], []
    for entry in g.tokens:
        if not isinstance(entry, (list, tuple)) or len(entry) != 2:
            return None
        strs.append(str(entry[0]))
        nll.append(-float(entry[1]))
    return (strs, nll) if nll else None


def _fork_summary(token_logprobs, topk_entropy=None):
    """Fork's trajectory accumulator over ONE sequence (one synthetic turn)."""
    lps = np.asarray(token_logprobs, dtype=float)
    if lps.size == 0:
        return None
    turn = {"token_logprobs": lps, "n_tokens": int(lps.size),
            "topk_entropy": (np.asarray(topk_entropy, dtype=float)
                             if topk_entropy is not None else None)}
    return _agentuq.fork_trajectory_summary([turn])


def _make_lexsim(metric: str):
    """sim(a, b) -> [0,1], symmetric."""
    if metric == "jaccard":
        def sim(a, b):
            sa, sb = set(a.lower().split()), set(b.lower().split())
            if not sa and not sb:
                return 1.0
            u = len(sa | sb)
            return (len(sa & sb) / u) if u else 0.0
        return sim
    if metric == "meteor":
        try:
            from nltk.translate.meteor_score import meteor_score
        except ImportError as e:
            raise ImportError("dlexsim metric='meteor' needs nltk (+ wordnet); "
                              f"or use metric='jaccard'. ({e})")

        def sim(a, b):
            ta, tb = a.split(), b.split()
            if not ta and not tb:
                return 1.0
            return 0.5 * (meteor_score([ta], tb) + meteor_score([tb], ta))
        return sim
    if metric == "rougel":
        try:
            from rouge_score import rouge_scorer
        except ImportError as e:
            raise ImportError(f"dlexsim metric='rougel' needs rouge_score. ({e})")
        scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)

        def sim(a, b):
            if not a.strip() and not b.strip():
                return 1.0
            return float(scorer.score(a, b)["rougeL"].fmeasure)
        return sim
    raise ValueError(f"dlexsim metric must be meteor|jaccard|rougel (got {metric!r})")
