"""Shared NLI weight cache for the SE and spectral scorers."""
from __future__ import annotations

import threading

from .._third_party import require

_CACHE: dict = {}
_LOCK = threading.Lock()

_MAX_LEN = 512

class _TruncatingTokenizer:
    """Delegates to a real tokenizer, forcing truncation on the encode paths."""

    _truncated = 0
    _total = 0

    def __init__(self, tok, max_len: int = _MAX_LEN):
        try:
            tok.truncation_side = "left"
        except Exception:
            pass
        self._tok = tok
        self._max_len = max_len

    def _kw(self, kwargs: dict) -> dict:
        kwargs.setdefault("truncation", True)
        kwargs.setdefault("max_length", self._max_len)
        return kwargs

    @classmethod
    def stats(cls) -> tuple:
        """(truncated, total) so far — callers snapshot this around a unit of work."""
        return cls._truncated, cls._total

    def _count(self, n_tokens: int) -> None:
        cls = type(self)
        cls._total += 1
        if n_tokens >= self._max_len:
            cls._truncated += 1

    def __call__(self, *args, **kwargs):
        out = self._tok(*args, **self._kw(kwargs))
        try:
            ids = out["input_ids"]
            self._count(len(ids[0]) if hasattr(ids, "__getitem__") and not isinstance(ids[0], int) else len(ids))
        except Exception:
            pass
        return out

    def encode(self, *args, **kwargs):
        out = self._tok.encode(*args, **self._kw(kwargs))
        try:
            self._count(len(out))
        except Exception:
            pass
        return out

    def encode_plus(self, *args, **kwargs):
        return self._tok.encode_plus(*args, **self._kw(kwargs))

    def batch_encode_plus(self, *args, **kwargs):
        return self._tok.batch_encode_plus(*args, **self._kw(kwargs))

    def __getattr__(self, name):
        return getattr(self._tok, name)

def device() -> str:
    import torch

    return "cuda" if torch.cuda.is_available() else "cpu"

def load(model_name: str, dev: str | None = None):
    """Return (tokenizer, model) for `model_name`, loading at most once per process."""
    require("torch", "transformers")
    dev = dev or device()
    key = (model_name, dev)
    with _LOCK:
        if key not in _CACHE:
            from transformers import AutoModelForSequenceClassification, AutoTokenizer

            tok = AutoTokenizer.from_pretrained(model_name)
            mdl = AutoModelForSequenceClassification.from_pretrained(model_name).to(dev)
            mdl.eval()
            _CACHE[key] = (_TruncatingTokenizer(tok), mdl)
        return _CACHE[key]
