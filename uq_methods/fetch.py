"""
Downloads the outside repos, only the folders we need

    python -m uq_methods.fetch                 # All repos
    python -m uq_methods.fetch SAR logtoku     # Only these
    python -m uq_methods.fetch --list          # Shows which ones are downloaded
"""
from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

from ._third_party import REPOS, download_dir


def _git(*args, cwd) -> str:
    out = subprocess.run(["git", *args], cwd=cwd, capture_output=True, text=True)
    if out.returncode:
        raise RuntimeError(f"git {args[0]} failed: {out.stderr.strip()}")
    return out.stdout.strip()


def current_commit(path: Path):
    """Gets the commit of the repo at path, None if it is not a git repo."""
    if not (path / ".git").exists():
        return None
    try:
        return _git("rev-parse", "HEAD", cwd=path)
    except RuntimeError:
        return None


def fetch(name: str) -> str:
    """Downloads one repo, does nothing if it is already there."""
    repo = REPOS[name]
    dest = download_dir() / name
    if dest.exists():
        if current_commit(dest) == repo.commit:
            return "already present"
        raise RuntimeError(f"{dest} is not at commit {repo.commit[:7]}, "
                           "move or delete it and run again")
    dest.parent.mkdir(parents=True, exist_ok=True)
    # Downloading to a temp folder first, so a stopped download does not leave half a repo
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        work = Path(tmp) / name
        work.mkdir()
        _git("init", "-q", cwd=work)
        _git("remote", "add", "origin", repo.url, cwd=work)
        _git("sparse-checkout", "set", "--no-cone", "/README*", "/LICENSE*",
             *(f"/{p}" for p in repo.paths), cwd=work)
        _git("fetch", "-q", "--depth", "1", "--filter=blob:none", "origin", repo.commit,
             cwd=work)
        _git("checkout", "-q", "--detach", "FETCH_HEAD", cwd=work)
        if current_commit(work) != repo.commit:
            raise RuntimeError(f"{name}: got the wrong commit")
        shutil.move(str(work), str(dest))
    return "downloaded"


def main(argv=None) -> int:
    p = argparse.ArgumentParser(prog="python -m uq_methods.fetch",
                                description="Downloads the outside repos.")
    p.add_argument("names", nargs="*", metavar="repo", help=f"any of: {', '.join(REPOS)}")
    p.add_argument("--list", action="store_true", help="show which repos are downloaded")
    args = p.parse_args(argv)
    unknown = [n for n in args.names if n not in REPOS]
    if unknown:
        p.error(f"unknown repo {', '.join(unknown)}; choose from {', '.join(REPOS)}")
    if shutil.which("git") is None:
        print("git is not installed or not on PATH.", file=sys.stderr)
        return 1

    print(f"Folder: {download_dir()}")
    failed = 0
    for name in args.names or REPOS:
        repo = REPOS[name]
        if args.list:
            here = current_commit(download_dir() / name) == repo.commit
            status = "present" if here else "not downloaded"
        else:
            try:
                status = fetch(name)
            except (RuntimeError, OSError) as e:
                status, failed = f"FAILED: {e}", failed + 1
        print(f"{name:<24} {repo.commit[:7]}  {status}", flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
