"""Tests for the methods that only need numpy."""
import math

import pytest

import uq_methods as u
from uq_methods import Generation


def test_there_are_21_methods_in_five_families():
    assert len(u.METHODS) == 21
    assert {family for _, family in u.METHODS.values()} == {
        "sampling-set", "single-sequence", "per-token-logits", "model-probe", "trajectory"}
    assert all(callable(fn) for fn, _ in u.METHODS.values())


def test_dlexsim_jaccard():
    assert u.dlexsim(["a b", "a b"], metric="jaccard") == pytest.approx(0.0)
    assert u.dlexsim(["a b", "c d"], metric="jaccard") == pytest.approx(1.0)
    assert u.dlexsim(["a b", "b c"], metric="jaccard") == pytest.approx(2 / 3)
    assert u.dlexsim(["a b"], metric="jaccard") is None
    with pytest.raises(ValueError):
        u.dlexsim(["a", "b"], metric="nope")


def test_ptrue():
    assert u.ptrue_uncertainty(0.75) == pytest.approx(0.25)
    assert u.ptrue_uncertainty(0.6, 0.2, reading="norm") == pytest.approx(0.25)
    assert u.ptrue_uncertainty(None) is None
    assert u.ptrue_uncertainty(0.6, reading="norm") is None
    assert u.ptrue_uncertainty_from_log_p_true(math.log(0.75)) == pytest.approx(0.25)


def test_ptrue_prompt_ends_where_the_model_should_answer():
    context = u.render_ptrue_context([{"role": "user", "content": "Capital of France?"}])
    prompt = u.build_ptrue_dialogue_prompt(context, "Paris", ["Lyon"])
    assert context == "User: Capital of France?"
    assert "Possible output: Paris\n" in prompt
    assert prompt.endswith("A) Yes\nB) No\nAnswer:")


def test_auq():
    out = u.auq_functionals([0.9, 0.5, 0.7])
    assert out == pytest.approx({"auq_last": 0.3, "auq_avg": 0.3, "auq_min": 0.5})
    assert u.auq_functionals([]) is None


def test_generation_properties():
    g = Generation("a", seq_logprob_sum=math.log(0.25), n_tokens=2)
    assert g.prob == pytest.approx(0.5)
    assert g.seq_nll == pytest.approx(math.log(4))
    assert Generation("a").mean_loglik is None
