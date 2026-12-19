"""D-layer derivations used by the v11.2-base planner (values come from the take, not from constants)."""

from __future__ import annotations

import numpy as np

from mix_automation.v11_2 import constants as K


def butterworth_atten_db(f_hz: np.ndarray, fc_hz: float, order: int) -> np.ndarray:
    """High-pass attenuation (dB, positive) of an order-``order`` Butterworth at ``f_hz``."""
    f = np.maximum(np.asarray(f_hz, dtype=np.float64), K.EPS_POWER)
    return 10.0 * np.log10(1.0 + (fc_hz / f) ** (2 * order))


def hpf_order() -> int:
    return round(K.HPF_SLOPE_DB_PER_OCT / K.BUTTERWORTH_DB_PER_OCT_PER_ORDER)


def hpf_cutoff_jnd(f0_track_hz: np.ndarray, order: int | None = None) -> float:
    """Highest HPF cutoff whose mean attenuation over the singer's lowest notes stays < 1 JND.

    "Lowest notes" = voiced frames at or below the ROBUST_LOW_PERCENTILE of the F0 track.
    Returns 0.0 when no F0 was measured (caller falls back to its legacy rule).
    """
    f0 = np.asarray(f0_track_hz, dtype=np.float64)
    f0 = f0[np.isfinite(f0) & (f0 > 0.0)]
    if f0.size == 0:
        return 0.0
    n = order or hpf_order()
    low = f0[f0 <= np.percentile(f0, K.ROBUST_LOW_PERCENTILE)]
    lo, hi = 0.0, float(np.min(low))
    for _ in range(int(K.BISECTION_ITERS)):
        mid = 0.5 * (lo + hi)
        if float(np.mean(butterworth_atten_db(low, mid, n))) <= K.JND_LEVEL_DB:
            lo = mid
        else:
            hi = mid
    return lo
