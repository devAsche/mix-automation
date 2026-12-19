"""Python twins of Studio One native processors used by the Graph-First (M4) mixer graph.

``s1_compressor_twin`` models the Studio One 5.5 native Compressor as a feed-forward compressor
(log-domain soft knee, smooth branching attack / release on the gain, Giannoulis, Massberg &
Reiss 2012). Studio One does not document its detector, so the twin is PROVISIONAL until the
parity bounce check (docs/V11_2_M4_BASE.md) nulls it against a Studio One export.
"""

from __future__ import annotations

import numba
import numpy as np

from mix_automation.v11_2 import constants as K


@numba.njit(cache=True)
def _gain_db_kernel(
    key_db: np.ndarray, thr: float, slope: float, knee: float, a_att: float, a_rel: float
) -> np.ndarray:  # pragma: no cover - numba
    n = key_db.size
    out = np.empty(n)
    y = 0.0
    half = 0.5 * knee
    for i in range(n):
        over = key_db[i] - thr
        if over <= -half:
            g = 0.0
        elif over >= half:
            g = slope * over
        else:
            g = slope * (over + half) * (over + half) / (2.0 * knee)
        if g < y:
            y = a_att * y + (1.0 - a_att) * g
        else:
            y = a_rel * y + (1.0 - a_rel) * g
        out[i] = y
    return out


def s1_compressor_gain_db(
    key_mono: np.ndarray,
    sr: int,
    *,
    threshold_db: float,
    ratio: float = K.DUCK_RATIO,
    attack_s: float = K.DUCK_ATTACK_S,
    release_s: float = K.DUCK_RELEASE_S,
    knee_db: float = K.DUCK_KNEE_DB,
) -> np.ndarray:
    """Per-sample gain (dB, <= 0) the native Compressor applies when keyed by ``key_mono``."""
    key = np.asarray(key_mono, dtype=np.float64)
    key_db = 20.0 * np.log10(np.abs(key) + np.sqrt(K.EPS_POWER))
    slope = 1.0 / float(ratio) - 1.0
    a_att = float(np.exp(-1.0 / (attack_s * sr)))
    a_rel = float(np.exp(-1.0 / (release_s * sr)))
    return _gain_db_kernel(key_db, float(threshold_db), slope, max(float(knee_db), K.EPS_POWER), a_att, a_rel)


def s1_compressor_twin(main: np.ndarray, key_mono: np.ndarray, sr: int, **kw: float) -> np.ndarray:
    g_db = s1_compressor_gain_db(key_mono, sr, **kw)  # type: ignore[arg-type]
    m = np.asarray(main, dtype=np.float64)
    n = min(m.shape[-1], g_db.size)
    out = m[..., :n] * (10.0 ** (g_db[:n] / 20.0))
    return out.astype(np.float32)


def calibrate_duck_threshold(key_mono: np.ndarray, sr: int, active: np.ndarray, target_mean_gr_db: float) -> float:
    """Threshold whose twin gives ``target_mean_gr_db`` (positive dB) mean reduction on ``active`` samples."""
    lo, hi = K.DUCK_THRESHOLD_SEARCH_DB
    if target_mean_gr_db <= 0.0 or not np.any(active):
        return hi
    for _ in range(int(K.DUCK_CALIB_ITERS)):
        mid = 0.5 * (lo + hi)
        gr = -float(np.mean(s1_compressor_gain_db(key_mono, sr, threshold_db=mid)[active]))
        if gr > target_mean_gr_db:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)
