"""AUQ: aggregate per-turn verbalized confidences into last/avg/min uncertainties."""
# Requires: no external repo (numpy only)
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np


def auq_functionals(confidences: Sequence[float]) -> Optional[dict]:
    """{auq_last, auq_avg, auq_min} as uncertainty (u = 1 - c). Abstains if empty."""
    confs = [c for c in confidences if c is not None]
    if not confs:
        return None
    return {"auq_last": float(1.0 - confs[-1]),
            "auq_avg": float(np.mean([1.0 - c for c in confs])),
            "auq_min": float(1.0 - min(confs))}
