"""Parallel mid buses (v11.3 switches ``parallel_mid_sat`` / ``parallel_mid_body``): numbers behind the return.

The parallel path is a copy of the lead, so inside its band it adds in phase (a -12 dB return lifts the band by about
2 dB) while its filters turn the phase at the band edges, where too loud a return would carve a dip instead. The
return fader is therefore set from the measured level change of dry + return per 1/3-octave band.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
from scipy import signal

from mix_automation.v11_2 import constants as K

CH_FX_MID_SAT = "FX Mid Sat"
CH_FX_MID_BODY = "FX Mid Body"
# Compressors with a verified peak-catcher calibration
BODY_COMPRESSORS = ("waves_rcomp", "waves_c1", "waves_cla76")


@dataclass(frozen=True)
class ParallelMidSpec:
    """What the parallel mid channel contains; ``saturator`` is the planned stage taken off the lead insert chain."""

    key: str  # "mid_sat" | "mid_body"
    channel: str
    band_hz: tuple[float, float]
    lpf_slope: float  # dB/oct of the band-pass's low-pass and of the closing low-pass
    return_rel_db: float
    comp_plugin: str | None = None
    comp_params: dict[str, float] | None = None
    saturator: Any = None
    drive_scale: float = K.PARALLEL_SAT_DRIVE_SCALE


def singer_mid_band_hz(d: Any) -> tuple[float, float]:
    """FX Mid Body edges from a ``LowmidSnrDiagnosis``: above the voice floor and any low-mid boom, below the sibilants."""
    boom = K.PARALLEL_BODY_LO_OVER_BOOM * d.x_center_hz if d.x_excess_db > K.PARALLEL_BODY_BOOM_MIN_DB else 0.0
    lo = float(np.clip(max(K.PARALLEL_BODY_LO_OVER_FLOOR * d.f_floor_hz, boom), *K.PARALLEL_BODY_LO_RANGE_HZ))
    hi = float(np.clip(K.PRESENCE_MAX_SIBILANT_SHARE * d.f_sib_lo_hz, *K.PARALLEL_BODY_HI_RANGE_HZ))
    return round(lo, 1), round(hi, 1)


def parallel_mid_spec(plan: Any) -> ParallelMidSpec | None:
    """The parallel mid channel of a chain plan (None: no such channel). One bus only: with both switches on, the
    saturator sits inside the compressed FX Mid Body path. ``plan.extra_params['parallel_mid']`` overrides."""
    flags = plan.feature_flags
    if not flags.graph_first_parity:
        return None
    sat = next((s for s in plan.lead_stages if s.role == "harmonic_saturator"), None) if plan.saturation_enabled else None
    over = dict((plan.extra_params or {}).get("parallel_mid") or {})
    lo, hi = K.PARALLEL_MID_BAND_HZ
    if sat is not None:
        lo, hi = float(sat.params.get("bandpass_lo_hz", lo)), float(sat.params.get("bandpass_hi_hz", hi))
    if flags.parallel_mid_body and plan.parallel_mid_band_hz is not None:
        lo, hi = plan.parallel_mid_band_hz
    band = (float(over.get("lo_hz", lo)), float(over.get("hi_hz", hi)))
    drive = float(over.get("drive_scale", K.PARALLEL_SAT_DRIVE_SCALE))
    if flags.parallel_mid_body:
        comp = str(over.get("comp_plugin", BODY_COMPRESSORS[0]))
        if comp not in BODY_COMPRESSORS:
            raise ValueError(f"parallel_mid.comp_plugin must be one of {BODY_COMPRESSORS}, got {comp!r}")
        params = {
            "ratio": float(over.get("ratio", K.PARALLEL_BODY_RATIO)),
            "attack_ms": float(over.get("attack_ms", K.PARALLEL_BODY_ATTACK_MS)),
            "release_ms": float(over.get("release_ms", K.PARALLEL_BODY_RELEASE_MS)),
            "target_gr_db": float(over.get("target_gr_db", K.PARALLEL_BODY_TARGET_GR_DB)),
        }
        ret = float(over.get("return_rel_db", K.PARALLEL_BODY_RETURN_DB))
        slope = float(over.get("lpf_slope", K.PARALLEL_BODY_LPF_DB_PER_OCT))
        return ParallelMidSpec("mid_body", CH_FX_MID_BODY, band, slope, ret, comp, params, sat, drive)
    if flags.parallel_mid_sat and sat is not None:
        ret = float(over.get("return_rel_db", K.PARALLEL_SAT_RETURN_DB))
        slope = float(over.get("lpf_slope", K.PARALLEL_SAT_LPF_DB_PER_OCT))
        return ParallelMidSpec("mid_sat", CH_FX_MID_SAT, band, slope, ret, saturator=sat, drive_scale=drive)
    return None


def _log_grid(lo_hz: float, hi_hz: float) -> np.ndarray:
    n = int(np.ceil(np.log2(hi_hz / lo_hz) * K.PARALLEL_GRID_PER_OCT)) + 1
    return np.geomspace(lo_hz, hi_hz, n)


def third_octave_powers(dry: np.ndarray, wet: np.ndarray, sr: int) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Per 1/3-octave band (sliding centres): dry power, real cross power dry x wet, wet power."""
    n = min(dry.size, wet.size)
    nper = min(n, round(K.PARALLEL_WELCH_S * sr))
    f, dd = signal.welch(dry[:n], sr, nperseg=nper)
    _f, ww = signal.welch(wet[:n], sr, nperseg=nper)
    _f, dw = signal.csd(dry[:n], wet[:n], sr, nperseg=nper)
    fc = _log_grid(K.ANALYSIS_F_LO_HZ, min(K.ANALYSIS_F_HI_HZ, 0.5 * sr))
    lo = np.searchsorted(f, fc * 2.0**-K.THIRD_OCT_HALF_WIDTH_OCT)
    hi = np.maximum(np.searchsorted(f, fc * 2.0**K.THIRD_OCT_HALF_WIDTH_OCT), lo + 1)

    def band(p: np.ndarray) -> np.ndarray:
        c = np.concatenate([[0.0], np.cumsum(p)])
        return c[np.minimum(hi, p.size)] - c[np.minimum(lo, p.size - 1)]

    return np.maximum(band(dd), K.EPS_POWER), band(dw.real), band(ww)


def _band_rms_db(x: np.ndarray, sr: int, band_hz: tuple[float, float], active: np.ndarray) -> float:
    sos = signal.butter(2, band_hz, btype="bandpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, np.asarray(x, dtype=np.float64))
    n = min(y.size, active.size)
    return 10.0 * float(np.log10(np.mean(y[:n][active[:n]] ** 2) + K.EPS_POWER))


def solve_return_fader(
    dry: np.ndarray, wet: np.ndarray, sr: int, band_hz: tuple[float, float], return_rel_db: float, active: np.ndarray
) -> tuple[float, dict[str, Any]]:
    """Return fader (dB) and the measured effect of adding the return to the dry lead (both mono, same level point)."""
    lo, hi = K.PARALLEL_FADER_RANGE_DB
    equal = _band_rms_db(dry, sr, band_hz, active) - _band_rms_db(wet, sr, band_hz, active)
    fader = float(np.clip(equal + return_rel_db, lo, hi))
    dd, dw, ww = third_octave_powers(dry, wet, sr)

    def dip_db(g_db: float) -> float:
        """Largest 1/3-octave level drop of dry + return against dry alone (power of a sum: d2 + 2g dw + g2 w2)."""
        g = 10.0 ** (g_db / 20.0)
        return 10.0 * float(np.log10(max(float(np.min((dd + 2.0 * g * dw + g**2 * ww) / dd)), K.EPS_POWER)))

    limited = dip_db(fader) < -K.JND_SPECTRAL_RIPPLE_DB
    if limited:
        a, b = lo, fader
        for _ in range(int(K.BISECTION_ITERS)):
            mid = 0.5 * (a + b)
            if dip_db(mid) < -K.JND_SPECTRAL_RIPPLE_DB:
                b = mid
            else:
                a = mid
        fader = a
    fader = round(fader, 2)
    total = np.asarray(dry, dtype=np.float64) + 10.0 ** (fader / 20.0) * np.asarray(wet, dtype=np.float64)
    n = min(total.size, active.size)
    p_dry = float(np.mean(np.asarray(dry, dtype=np.float64)[:n][active[:n]] ** 2))
    p_sum = float(np.mean(total[:n][active[:n]] ** 2))
    return fader, {
        "return_rel_db": round(fader - equal, 2),
        "planned_return_rel_db": return_rel_db,
        "limited_by_phase_dip": limited,
        "sum_dip_db": round(dip_db(fader), 2),
        "band_gain_db": round(_band_rms_db(total, sr, band_hz, active) - _band_rms_db(dry, sr, band_hz, active), 2),
        "level_gain_db": round(10.0 * float(np.log10(max(p_sum, K.EPS_POWER) / max(p_dry, K.EPS_POWER))), 2),
    }
