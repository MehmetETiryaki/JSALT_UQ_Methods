"""Outside repos the methods use, and the errors for when one is missing."""
from __future__ import annotations

import importlib.util
import os
from pathlib import Path
from typing import NamedTuple, Optional

INSTALL_ALL = ('pip install "uq_methods[all] @ '
               'git+https://github.com/MehmetETiryaki/JSALT_UQ_Methods"')


class Repo(NamedTuple):
    url: str
    commit: str
    env: str  # Set this to use your own clone
    paths: tuple  # Only these are downloaded


REPOS = {
    "semantic_uncertainty": Repo(
        "https://github.com/jlko/semantic_uncertainty",
        "a8d9aa8cecd5f3bec09b19ae38ab13552e0846f4",
        "SEMANTIC_UNCERTAINTY_ROOT", ("semantic_uncertainty/uncertainty",)),
    "agentuq": Repo(
        "https://github.com/deeplearning-wisc/agentuq",
        "364d9a02b68c830c9b7657508173f43afa69e0cc",
        "AGENTUQ_ROOT", ("src/tau2/__init__.py", "src/tau2/utils")),
    "UQ-NLG": Repo(
        "https://github.com/zlin7/UQ-NLG",
        "ecaea91741a6c1076e9069b56d32a9929eea8ff9",
        "UQNLG_ROOT", ("pipeline",)),
    "kernel-language-entropy": Repo(
        "https://github.com/AlexanderVNikitin/kernel-language-entropy",
        "17290938778e4a665e6c66ac77a6aad85b6e6364",
        "KLE_ROOT", ("kle",)),
    "SAR": Repo(
        "https://github.com/jinhaoduan/SAR",
        "d45e01b55ab69d7578f98ac0be7658cc17824d4f",
        "SAR_ROOT", ("src",)),
    "multi-turn-conf": Repo(
        "https://github.com/caiqizh/multi-turn-conf",
        "d0f1a959175ef273dac38509e7e2e1ef7ae9ac52",
        "MTC_ROOT", ("src",)),
    "logtoku": Repo(
        "https://github.com/MaHuanAAA/logtoku",
        "7790eeb70cd242a54e3ec80aa8a833669b3fe8f4",
        "LOGTOKU_ROOT", ("SenU",)),
    "MATU": Repo(
        "https://github.com/tiejin98/MATU",
        "3b7c13718ffbbcf22fd5ce0b1bd7b4a15a80d02b",
        "MATU_ROOT", ("matu",)),
    "agent-tracer": Repo(
        "https://github.com/sinatayebati/agent-tracer",
        "dba3de264c886aa98af1fa2779dd49f7aed8cf92",
        "AGENT_TRACER_ROOT", ("src/tau2/metrics",)),
}


class MissingRepoError(ImportError):
    """An outside repo is not downloaded."""


class MissingPackageError(ImportError):
    """A Python package is not installed."""


def download_dir() -> Path:
    """Returns the folder repos are downloaded to, can be changed with UQ_METHODS_THIRD_PARTY."""
    override = os.getenv("UQ_METHODS_THIRD_PARTY")
    if override:
        return Path(override).expanduser().resolve()
    return Path.home() / ".cache" / "uq_methods" / "third_party"


def third_party_root(name: str) -> Path:
    """
    Finds the path of a repo, the path might not exist if it is not downloaded

    Args:
        name (str): Name of the repo in REPOS, for example "SAR"
    """
    own = os.getenv(REPOS[name].env)
    if own:
        return Path(own).expanduser().resolve()
    if not os.getenv("UQ_METHODS_THIRD_PARTY"):
        # third_party can also be next to this repo or inside it
        checkout = Path(__file__).resolve().parents[1]
        for base in (checkout.parent / "third_party", checkout / "third_party"):
            if (base / name).is_dir():
                return base / name
    return download_dir() / name


def missing_repo(name: str, tried=()) -> MissingRepoError:
    """Creates the error that tells which repo to download."""
    looked = ", ".join(str(t) for t in tried) or str(third_party_root(name))
    return MissingRepoError(
        f"This method needs {REPOS[name].url}, which is not downloaded.\n"
        f"Run:  python -m uq_methods.fetch {name}\n"
        f"If you already have it, set {REPOS[name].env} to its path (commit {REPOS[name].commit[:7]}).\n"
        f"Looked in: {looked}")


def require(*packages: str) -> None:
    """Checks that the packages are installed, raises an error with the missing ones."""
    missing = [p for p in packages if importlib.util.find_spec(p) is None]
    if missing:
        raise MissingPackageError(
            f"Missing Python packages: {', '.join(missing)}\nRun:  {INSTALL_ALL}")
