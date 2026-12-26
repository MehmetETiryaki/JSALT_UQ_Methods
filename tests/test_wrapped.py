"""
Tests for the methods that use the original repos
The models are replaced with fake ones, so nothing is downloaded and we can calculate the results by hand
"""
import importlib.util
import math
import os

import numpy as np
import pytest

import uq_methods as u
from uq_methods import Generation
from uq_methods import _common as c
from uq_methods._third_party import third_party_root

TEST_ALL = os.getenv("UQ_METHODS_TEST_ALL") == "1"


def needs(*packages, repo=None):
    """Skips the test if a package or repo is missing."""
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if repo and not third_party_root(repo).is_dir():
        missing.append(f"repo {repo}")
    return pytest.mark.skipif(bool(missing) and not TEST_ALL,
                              reason="not installed: " + ", ".join(missing))


def gens(*texts, logprob=-1.0):
    return [Generation(t, logprob, 1, [(t, logprob)]) for t in texts]


CONTRADICT, NEUTRAL, ENTAIL = 0, 1, 2


class FakeNLI:
    """Gives entailment if the last words are the same, contradiction otherwise."""

    def label(self, a, b):
        return ENTAIL if a.split()[-1] == b.split()[-1] else CONTRADICT

    def check_implication(self, a, b, **_):  # For semantic_entropy
        return self.label(a, b)

    def batch_logits(self, s1, s2, bs=64):  # For the others
        import torch
        out = torch.full((len(s1), 3), -100.0)
        for i, (a, b) in enumerate(zip(s1, s2)):
            out[i, self.label(a, b)] = 100.0
        return out


# sampling-set

@needs("torch", "transformers", "wandb", "evaluate", "openai", repo="semantic_uncertainty")
def test_semantic_entropy(monkeypatch):
    monkeypatch.setattr(c._se, "get_entailment", lambda cfg=None: FakeNLI())
    two_two = gens("it is Paris", "Paris", "it is Lyon", "Lyon")
    assert u.semantic_entropy(gens("it is Paris", "Paris")) == pytest.approx(0.0)
    assert u.semantic_entropy(two_two) == pytest.approx(math.log(2))
    # Same likelihoods, so grey should be equal to black
    assert u.semantic_entropy(two_two, kind="grey") == pytest.approx(math.log(2))
    assert u.semantic_entropy([]) is None


@needs("torch", "transformers", "wandb", "evaluate", "openai", repo="semantic_uncertainty")
def test_predictive_entropy_is_the_mean_of_per_token_nll():
    gens = [Generation("a", -2.0, 2), Generation("b", -6.0, 2)]     # 1.0 and 3.0 per token
    assert u.predictive_entropy(gens) == pytest.approx(2.0)
    assert u.predictive_entropy([Generation("a")]) is None


@needs("torch", "transformers", "sklearn", "pandas", "matplotlib", repo="UQ-NLG")
def test_spectral_uq(monkeypatch):
    monkeypatch.setattr(c._spectral, "get_nli", lambda name, cfg=None: FakeNLI())
    same, split = gens("Paris", "it is Paris"), gens("Paris", "Lyon")
    # eigv is the number of different answers here
    assert u.spectral_uq(same) == pytest.approx(1.0, abs=1e-5)
    assert u.spectral_uq(split) == pytest.approx(2.0, abs=1e-5)
    assert u.spectral_uq(same, metric="degree") == pytest.approx(0.0, abs=1e-5)
    assert u.spectral_uq(split, metric="degree") == pytest.approx(1.0, abs=1e-5)
    assert u.spectral_uq(same, metric="eccentricity") == pytest.approx(0.0, abs=1e-5)
    assert u.spectral_uq(split, metric="eccentricity") == pytest.approx(1.0, abs=1e-5)
    assert u.spectral_uq(gens("Paris")) is None


@needs("torch", "transformers", "networkx", "wandb", "datasets",
       repo="kernel-language-entropy")
def test_kernel_language_entropy(monkeypatch):
    monkeypatch.setattr(c._spectral, "get_nli", lambda name, cfg=None: FakeNLI())
    # No edges, so entropy is the maximum (1 after scaling)
    assert u.kernel_language_entropy(gens("Paris", "Lyon")) == pytest.approx(1.0)
    # One edge with weight 2, Laplacian eigenvalues are 0 and 4
    k = math.exp(-4 * 0.3)
    p = np.array([1, k]) / (1 + k)
    expected = -(p * np.log(p)).sum() / math.log(2)
    assert u.kernel_language_entropy(gens("Paris", "it is Paris")) == pytest.approx(expected)


@needs("torch", "transformers")
def test_semantic_density(monkeypatch):
    monkeypatch.setattr(c._spectral, "get_nli", lambda name, cfg=None: FakeNLI())
    agree, disagree = Generation("it is Paris", math.log(0.75), 1), Generation("Lyon", math.log(0.25), 1)
    assert u.semantic_density([agree], "Paris") == pytest.approx(0.0)
    assert u.semantic_density([disagree], "Paris") == pytest.approx(1.0)
    assert u.semantic_density([agree, disagree], "Paris") == pytest.approx(0.25)
    assert u.semantic_density([agree], "") is None


@needs("tqdm", "matplotlib", "pandas", "scipy", repo="multi-turn-conf")
def test_self_consistency():
    assert u.self_consistency("Paris", ["paris", "Paris"]) == pytest.approx(0.0)
    assert u.self_consistency("Paris", ["Paris", "Lyon", "Lyon", "Lyon"]) == pytest.approx(0.75)
    assert u.self_consistency("Paris", []) is None


class FakeCrossEncoder:
    def predict(self, pairs):
        return [0.5] * len(pairs)


@needs("torch", repo="SAR")
def test_sar(monkeypatch):
    monkeypatch.setattr(c._sar, "_cross_encoder", lambda name: FakeCrossEncoder())
    g = [Generation(t, math.log(0.5), 2, [(t, 0.0), ("!", math.log(0.5))]) for t in "ab"]
    # -log(0.5 + 0.5 * 0.5 / t) with t = 1
    assert u.sar(g, temperature=1.0) == pytest.approx(-math.log(0.75), abs=1e-5)
    # Every token has the same relevance, so this is the mean NLL
    nll = math.log(2) / 2
    assert u.sar(g, method="tokensar") == pytest.approx(nll, abs=1e-5)
    p = math.exp(-nll)
    assert u.sar(g, method="sar", temperature=1.0) == pytest.approx(-math.log(1.5 * p), abs=1e-5)
    assert u.sar(g[:1]) is None


@needs("nltk")
def test_dlexsim_meteor_scores_identical_one_word_answers_as_half():
    # METEOR gives 0.5 to a one word exact match
    assert u.dlexsim(["Paris", "Paris"]) == pytest.approx(0.5)


@needs("rouge_score")
def test_dlexsim_rougel():
    assert u.dlexsim(["a b", "a b"], metric="rougel") == pytest.approx(0.0)
    assert u.dlexsim(["a b", "a c"], metric="rougel") == pytest.approx(0.5)


# single-sequence

HALVES = [math.log(0.5), math.log(0.5)]
MIXED = [math.log(0.5), math.log(0.25)]


@needs("loguru", "pydantic", "deepdiff", "dotenv", "toml", "yaml", "addict", repo="agentuq")
def test_token_likelihood_methods():
    assert u.trajectory_nll(MIXED) == pytest.approx(math.log(8))
    assert u.avg_token_nll(MIXED) == pytest.approx(math.log(8) / 2)
    assert u.perplexity(HALVES) == pytest.approx(2.0)
    assert u.min_chosen_prob(MIXED) == pytest.approx(-0.25)


@needs("loguru", "pydantic", "deepdiff", "dotenv", "toml", "yaml", "addict", repo="agentuq")
def test_mean_topk_entropy():
    assert u.mean_topk_entropy(HALVES, [0.2, 0.4]) == pytest.approx(0.3)
    assert u.mean_topk_entropy(HALVES, None) is None
    assert u.mean_topk_entropy(HALVES, [math.nan, math.nan]) is None


@needs("loguru", "pydantic", "deepdiff", "dotenv", "toml", "yaml", "addict", repo="agentuq")
@pytest.mark.parametrize("fn", [u.trajectory_nll, u.avg_token_nll, u.perplexity,
                                u.min_chosen_prob])
def test_token_methods_abstain_on_an_empty_sequence(fn):
    assert fn([]) is None


# per-token-logits

@needs("scipy", repo="logtoku")
def test_logtoku():
    # EU = 2 / (2 + 2), AU = digamma(3) - digamma(2) = 0.5
    assert u.logtoku([[1.0, 1.0]]) == pytest.approx(0.25)
    assert u.logtoku([[1.0, 1.0], [1.0, 1.0]], method="topk_logtu") == pytest.approx(0.25)
    assert u.logtoku([[1.0]]) is None
    assert u.logtoku([]) is None


# model-probe

def token(tok, **alternatives):
    top = [{"token": t, "logprob": math.log(p)} for t, p in alternatives.items()]
    return {"token": tok, "logprob": top[0]["logprob"], "top_logprobs": top}


@needs("tqdm", "matplotlib", "pandas", "scipy", repo="multi-turn-conf")
def test_verbalized_confidence():
    assert u.parse_verbalized_confidence(r"### Confidence: \boxed{85}") == pytest.approx(0.15)
    assert u.parse_verbalized_confidence("I am not sure") is None
    assert "{Question}" in u.verbalized_confidence_templates()["vanilla_verb"]


@needs("tqdm", "matplotlib", "pandas", "scipy", repo="multi-turn-conf")
def test_psuff_yes_no_returns_confidence():
    assert u.psuff_yesno_from_logprob_content([token("yes", yes=0.6, no=0.2)]) == pytest.approx(0.75)


@needs("tqdm", "matplotlib", "pandas", "scipy", repo="multi-turn-conf")
def test_psuff_ab():
    answer = token("A", A=0.6, B=0.2)
    assert u.psuff_ab_from_text("A", [answer]) == pytest.approx(0.75)
    assert u.psuff_ab_from_text("**A", [token("**", x=0.9), answer]) == pytest.approx(0.75)
    assert u.psuff_ab_from_text("neither", [answer]) is None


# trajectory

STEPS = [{"ui": 0.1, "da": 0.2, "do_agent": 0.3, "do_user": None},
         {"ui": 0.5, "da": 0.1, "do_agent": 0.2, "do_user": 0.1}]


@needs("loguru", "pydantic", repo="agent-tracer")
def test_tracer_and_saup(monkeypatch):
    monkeypatch.setattr(c._tracer, "_EMB_MODEL", object())  # Scores do not use the model
    # Step risks are 0.3 and 0.5, takes the worst one
    assert u.tracer(STEPS) == pytest.approx(0.5)
    # Weights are 1 + 4 * da + 5 * do_agent = 3.3 and 2.4
    assert u.saup(STEPS) == pytest.approx(math.sqrt((0.33 ** 2 + 1.2 ** 2) / 2))
    assert u.tracer([]) is None and u.saup([]) is None


@needs("loguru", "pydantic", repo="agent-tracer")
def test_tracer_step_helpers(monkeypatch):
    class Embedder:
        def encode(self, text):
            return [1.0, 0.0] if "weather" in text else [0.0, 1.0]

    monkeypatch.setattr(c._tracer, "_EMB_MODEL", Embedder())
    monkeypatch.setattr(c._tracer, "_EMB_CACHE", {})
    assert u.tracer_inference_gap("get weather", "weather: sunny") == pytest.approx(0.0)
    assert u.tracer_inference_gap("get weather", "error") == pytest.approx(1.0)
    assert u.tracer_hybrid_repetition("weather now", ["weather now"]) == pytest.approx(1.0)
    call = {"name": "get", "arguments": {"id": 1}}
    assert u.tracer_tool_repetition([call], [[call]]) == 1.0
    logprobs = {"content": [{"token": "the", "logprob": -3.0}, {"token": "flight", "logprob": -1.0}]}
    assert u.tracer_normalized_entropy(logprobs) == pytest.approx(1.0)  # "the" is a stop word


@needs("tensorly", "sentence_transformers", repo="MATU")
def test_matu(monkeypatch):
    vectors = {"a": [1.0, 0, 0, 0], "b": [0, 1.0, 0, 0], "c": [0, 0, 1.0, 0]}

    class Embedder:
        def get_sentence_embedding_dimension(self):
            return 4

        def encode(self, texts, **_):
            return np.array([vectors[t] for t in texts])

    monkeypatch.setattr(c._matu, "get_embedder", lambda name, dim=None: Embedder())
    run = lambda *texts: [{"role": "assistant", "output": t} for t in texts]
    out = u.matu_task_uncertainty({"same": [run("a"), run("a")], "different": [run("a"), run("b")]},
                                  roles=["assistant"], max_rank=1)
    # Same runs fit in rank 1, for two orthogonal runs one of them is left out
    assert out["same"] == pytest.approx(0.0, abs=1e-6)
    assert out["different"] == pytest.approx(math.sqrt(0.5), abs=1e-3)
