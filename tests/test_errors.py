"""Tests that a missing repo gives an error with the command to run."""
import subprocess
import sys

import pytest

from uq_methods import MissingPackageError, fetch
from uq_methods._third_party import REPOS, require

GENS = "[u.Generation('a b', -1.0, 2), u.Generation('c d', -1.0, 2)]"
STEPS = "[{'ui': 0.1}]"
CALLS = [
    ("agentuq", "u.avg_token_nll([-1.0])"),
    ("semantic_uncertainty", f"u.predictive_entropy({GENS})"),
    ("semantic_uncertainty", f"u.semantic_entropy({GENS})"),
    ("UQ-NLG", f"u.spectral_uq({GENS})"),
    ("kernel-language-entropy", f"u.kernel_language_entropy({GENS})"),
    ("SAR", f"u.sar({GENS})"),
    ("multi-turn-conf", "u.self_consistency('a', ['a'])"),
    ("multi-turn-conf", "u.parse_verbalized_confidence('85')"),
    ("multi-turn-conf", "u.psuff_ab_from_text('A', [])"),
    ("logtoku", "u.logtoku([[2.0, 1.0]])"),
    ("agent-tracer", f"u.tracer({STEPS})"),
    ("agent-tracer", f"u.saup({STEPS})"),
    ("MATU", "u.matu_task_uncertainty({})"),
]


@pytest.mark.parametrize("repo,call", CALLS, ids=[c.split("(")[0][2:] for _, c in CALLS])
def test_missing_repo_message(repo, call, tmp_path, monkeypatch):
    for r in REPOS.values():
        monkeypatch.delenv(r.env, raising=False)
    monkeypatch.setenv("UQ_METHODS_THIRD_PARTY", str(tmp_path))
    # New process, because another test might have already loaded the repo
    code = (f"import uq_methods as u\n"
            f"try:\n    {call}\n"
            f"except u.MissingRepoError as e:\n    print(e)\n")
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
    assert f"python -m uq_methods.fetch {repo}" in out.stdout, out.stdout + out.stderr


def test_missing_package_message():
    with pytest.raises(MissingPackageError, match=r"no_such_pkg(.|\n)*pip install"):
        require("math", "no_such_pkg")


def test_fetch_lists_every_pin(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("UQ_METHODS_THIRD_PARTY", str(tmp_path))
    assert fetch.main(["--list"]) == 0
    out = capsys.readouterr().out
    assert all(name in out and repo.commit[:7] in out for name, repo in REPOS.items())


def test_fetch_refuses_to_touch_a_folder_at_another_commit(tmp_path, monkeypatch):
    monkeypatch.setenv("UQ_METHODS_THIRD_PARTY", str(tmp_path))
    (tmp_path / "SAR").mkdir()
    (tmp_path / "SAR" / "mine.txt").write_text("keep")
    assert fetch.main(["SAR"]) == 1
    assert (tmp_path / "SAR" / "mine.txt").read_text() == "keep"
