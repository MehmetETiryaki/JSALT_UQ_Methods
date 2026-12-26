"""Uncertainty methods for language models and agents, one method per module.

Conventions: higher score == more uncertain; a method returns None to abstain.
See README.md for the input contracts. `METHODS` maps name -> (callable, family).
"""
from ._common import Generation
from ._third_party import MissingPackageError, MissingRepoError

from .semantic_entropy import semantic_entropy
from .predictive_entropy import predictive_entropy
from .dlexsim import dlexsim
from .spectral_uq import spectral_uq
from .kernel_language_entropy import kernel_language_entropy
from .semantic_density import semantic_density
from .self_consistency import self_consistency
from .sar import sar

from .avg_token_nll import avg_token_nll
from .trajectory_nll import trajectory_nll
from .perplexity import perplexity
from .min_chosen_prob import min_chosen_prob
from .mean_topk_entropy import mean_topk_entropy

from .logtoku import logtoku

from .ptrue import (ptrue_uncertainty, ptrue_uncertainty_from_log_p_true,
                    build_ptrue_dialogue_prompt, build_ptrue_dialogue_few_shot,
                    render_ptrue_context)
from .verbalized_confidence import (verbalized_confidence_templates,
                                    parse_verbalized_confidence)
from .psuff import psuff_ab_from_text, psuff_yesno_from_logprob_content

from .tracer import (tracer, tracer_normalized_entropy, tracer_inference_gap,
                     tracer_hybrid_repetition, tracer_tool_repetition)
from .saup import saup
from .matu import matu_task_uncertainty
from .auq import auq_functionals

METHODS = {
    "semantic_entropy":        (semantic_entropy,        "sampling-set"),
    "predictive_entropy":      (predictive_entropy,      "sampling-set"),
    "dlexsim":                 (dlexsim,                 "sampling-set"),
    "spectral_uq":             (spectral_uq,             "sampling-set"),
    "kernel_language_entropy": (kernel_language_entropy, "sampling-set"),
    "semantic_density":        (semantic_density,        "sampling-set"),
    "self_consistency":        (self_consistency,        "sampling-set"),
    "sar":                     (sar,                     "sampling-set"),
    "avg_token_nll":           (avg_token_nll,           "single-sequence"),
    "trajectory_nll":          (trajectory_nll,          "single-sequence"),
    "perplexity":              (perplexity,              "single-sequence"),
    "min_chosen_prob":         (min_chosen_prob,         "single-sequence"),
    "mean_topk_entropy":       (mean_topk_entropy,       "single-sequence"),
    "logtoku":                 (logtoku,                 "per-token-logits"),
    "ptrue_uncertainty":       (ptrue_uncertainty,       "model-probe"),
    "parse_verbalized_confidence": (parse_verbalized_confidence, "model-probe"),
    "psuff_ab_from_text":      (psuff_ab_from_text,      "model-probe"),
    "tracer":                  (tracer,                  "trajectory"),
    "saup":                    (saup,                    "trajectory"),
    "matu_task_uncertainty":   (matu_task_uncertainty,   "trajectory"),
    "auq_functionals":         (auq_functionals,         "trajectory"),
}
