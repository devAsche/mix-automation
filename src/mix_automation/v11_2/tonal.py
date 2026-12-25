"""Low-mid and presence decisions from the voice against its own backing (v11.3 ``lowmid_snr_excess_eq``).

The v11 rules compare the voice with one average spectrum and cut at fixed 185 / 440 Hz, whatever the singer's register and
whatever the backing leaves free. Here both come from the song:

- ``measure_lowmid_snr``: on the sung vowels, how far the voice stands over the backing in each ERB band between the
  singer's body floor and the intelligibility core, relative to how far it stands over it in the core. Both signals' levels
  cancel out of that difference.
- ``plan_lowmid_eq``: a small static cut before the compressors when the excess is there most of the time, a dynamic cut
  after them for what is left, and a wide presence lift in the backing's least crowded band when the core lags far behind.
  No cut reaches below the voice floor.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mix_automation.v11.models import LowmidSnrDiagnosis
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import (
    band_excitation,
    build_erb_bank,
    erb_number,
    sii_core_edges_hz,
    stft_power,
    to_db,
)
from mix_automation.v11_2.perceptual import _sibilant_mask, sibilant_low_edge_hz, voice_floor_hz
from mix_automation.v11_2.syllables import LocalSyllableMap


@dataclass(frozen=True)
class LowmidEqPlan:
    center_hz: float
    q: float
    static_db: float               # gain before the compressors (<= 0; 0 = no band)
    dynamic_target_db: float       # attenuation of the boomiest fifth of the frames after them (0 = no band)
    dynamic_range_db: float
    voice_body_hz: tuple[float, float]  # fundamentals of the low register: the dynamic band must leave them alone
    presence_hz: float
    presence_db: float             # 0 = no lift

    def presence_with(self, mic_gain_db: float) -> float:
        """Presence gain when the microphone correction asks for ``mic_gain_db`` in the same place.

        Both boosts serve the same words, so the larger one counts. A cut asked for by the average spectrum gives way as the
        core falls behind the backing: it would bury the words further.
        """
        l_lo, l_hi = K.PRESENCE_LIFT_DB
        if self.presence_db <= 0.0 or mic_gain_db >= self.presence_db:
            return mic_gain_db
        lagging = (self.presence_db - l_lo) / (l_hi - l_lo)
        return self.presence_db + (1.0 - lagging) * min(mic_gain_db, 0.0)


def peaking_edges_hz(center_hz: float, q: float) -> tuple[float, float]:
    """Frequencies where a peaking EQ has half its gain (dB)."""
    a = 1.0 / (2.0 * q)
    root = float(np.sqrt(1.0 + a * a))
    return center_hz * (root - a), center_hz * (root + a)


def q_for_lower_edge(center_hz: float, lower_hz: float) -> float:
    """Q of the widest peaking EQ at ``center_hz`` whose lower half-gain edge stays at or above ``lower_hz``."""
    r = lower_hz / center_hz
    return r / max(1.0 - r * r, K.EPS_POWER)


def _smooth_bands(p: np.ndarray) -> np.ndarray:
    """1-2-1 average over neighbouring ERB bands (single harmonics of a steady note must not read as a resonance)."""
    e = np.pad(p, 1, mode="edge")
    return 0.5 * (e[1:-1] + 0.5 * (e[:-2] + e[2:]))


def _runs(mask: np.ndarray) -> list[np.ndarray]:
    """Index groups of consecutive True values."""
    idx = np.flatnonzero(mask)
    return [g for g in np.split(idx, np.flatnonzero(np.diff(idx) > 1) + 1) if g.size]


def measure_lowmid_snr(
    vocal_mono: np.ndarray,
    backing_mono: np.ndarray,
    sr: int,
    f0_p10_hz: float,
    syllables: LocalSyllableMap,
    voicing: np.ndarray,
) -> LowmidSnrDiagnosis | None:
    """Low-mid excess of the voice over the backing on the nuclei of clearly sung syllables (None: not measurable)."""
    n = min(vocal_mono.size, backing_mono.size)
    v = np.asarray(vocal_mono, dtype=np.float64)[:n]
    b = np.asarray(backing_mono, dtype=np.float64)[:n]
    voiced = voicing >= 0.5
    if f0_p10_hz <= 0.0 or not np.any(b) or int(np.count_nonzero(voiced)) < K.MIN_SCORED_SYLLABLES:
        return None
    freqs, times, power = stft_power(v, sr)
    bank = build_erb_bank(freqs, sr)
    ev = band_excitation(power, bank)
    eb = band_excitation(stft_power(b, sr)[2], bank)

    active = np.zeros(times.size, dtype=bool)
    nuclei: list[np.ndarray] = []
    for s, ok in zip(syllables.syllables, voiced, strict=True):
        active[np.searchsorted(times, s.onset_s) : np.searchsorted(times, s.end_s)] = True
        frames = np.arange(np.searchsorted(times, s.nucleus_start_s), np.searchsorted(times, s.nucleus_end_s, side="right"))
        if ok and frames.size:
            nuclei.append(frames)
    if len(nuclei) < K.MIN_SCORED_SYLLABLES:
        return None

    f_floor = voice_floor_hz(np.asarray([f0_p10_hz]))
    f_cross, f_core_hi = sii_core_edges_hz()
    f_sib = max(sibilant_low_edge_hz(ev, bank, _sibilant_mask(ev, bank, active, f_core_hi), f_core_hi), f_cross)
    core = bank.select(f_cross, f_sib)
    low = np.flatnonzero(bank.select(f_floor, f_cross))
    if low.size == 0 or not np.any(core):
        return None

    def excess_db(pv: np.ndarray, pb: np.ndarray) -> np.ndarray:
        """SNR of each band minus the SNR of the whole core."""
        core_snr = float(to_db(np.sum(pv[core])) - to_db(np.sum(pb[core])))
        return to_db(_smooth_bands(pv)) - to_db(_smooth_bands(pb)) - core_snr

    every = np.concatenate(nuclei)
    pv, pb = np.mean(ev[:, every], axis=1), np.mean(eb[:, every], axis=1)
    ex = excess_db(pv, pb)
    pv_s = _smooth_bands(pv)
    regions = [low[g] for g in _runs(ex[low] > K.JND_LEVEL_DB)]
    x_db = x_persistent = 0.0
    center = float(np.sqrt(f_floor * f_cross))
    width_oct = float(np.log2(f_cross / f_floor))
    if regions:
        region = max(regions, key=lambda r: float(np.sum(pv_s[r] * ex[r])))
        # Averaged over the energy of the whole low-mid range: one strong formant band alone is not a boomy voice
        x_db = float(np.sum(pv_s[region] * ex[region]) / np.sum(pv_s[low]))
        w = pv_s[region] * ex[region] / float(np.sum(pv_s[region] * ex[region]))
        pos = np.log2(bank.center_hz[region])
        mean = float(w @ pos)
        center = float(2.0**mean)
        width_oct = max(K.FWHM_PER_SIGMA * float(np.sqrt(w @ (pos - mean) ** 2)), 2.0 * K.THIRD_OCT_HALF_WIDTH_OCT)
        each = []
        for fr in nuclei:
            sv, sb = np.mean(ev[:, fr], axis=1), np.mean(eb[:, fr], axis=1)
            over = np.maximum(excess_db(sv, sb)[region], 0.0)
            ss = _smooth_bands(sv)
            each.append(float(np.sum(ss[region] * over) / max(float(np.sum(ss[low])), K.EPS_POWER)))
        x_persistent = min(x_db, float(np.percentile(each, K.LOWMID_PERSISTENT_PERCENTILE)))

    # Least crowded band for the voice: where the backing dips most below its own spectral slope across the core
    slope = np.flatnonzero(bank.select(f_cross, f_core_hi))
    cam = erb_number(bank.center_hz)
    level = to_db(_smooth_bands(pb))
    fit = np.polyfit(cam[slope], level[slope], 1)
    lo, hi = K.PRESENCE_POCKET_HZ
    band = np.flatnonzero(bank.select(lo, min(hi, K.PRESENCE_MAX_SIBILANT_SHARE * f_sib)))
    pocket = float(bank.center_hz[band[int(np.argmin(level[band] - np.polyval(fit, cam[band])))]]) if band.size else 0.0

    r = K.REPORT_DECIMALS
    return LowmidSnrDiagnosis(
        n_syllables=len(nuclei),
        f0_p10_hz=round(float(f0_p10_hz), r),
        f_floor_hz=round(f_floor, r),
        f_cross_hz=round(f_cross, r),
        f_sib_lo_hz=round(f_sib, r),
        x_excess_db=round(x_db, r),
        x_persistent_db=round(x_persistent, r),
        x_center_hz=round(center, r),
        x_width_oct=round(width_oct, r),
        presence_pocket_hz=round(pocket, r),
    )


def plan_lowmid_eq(d: LowmidSnrDiagnosis) -> LowmidEqPlan:
    """EQ moves for a measured excess. Every move is zero for a voice that sits evenly over its backing."""
    center = max(d.x_center_hz, K.LOWMID_MIN_CENTER_HZ, K.LOWMID_CENTER_OVER_FLOOR * d.f_floor_hz)
    q_lo, q_hi = K.LOWMID_Q_RANGE
    q = float(np.clip(1.0 / (2.0 ** (0.5 * d.x_width_oct) - 2.0 ** (-0.5 * d.x_width_oct)), q_lo, q_hi))
    q = max(q, q_for_lower_edge(center, K.LOWMID_EDGE_OVER_FLOOR * d.f_floor_hz))

    static = 0.0
    if d.x_persistent_db > K.LOWMID_STATIC_MIN_DB:
        static = -min(K.LOWMID_STATIC_SHARE * d.x_persistent_db, K.LOWMID_STATIC_MAX_DB)
    left = K.LOWMID_DYNAMIC_SHARE * (d.x_excess_db + static)
    t_lo, t_hi = K.LOWMID_DYNAMIC_TARGET_DB
    target = min(left, t_hi) if left >= t_lo else 0.0

    lift = 0.0
    if d.x_excess_db > K.PRESENCE_MIN_EXCESS_DB and d.presence_pocket_hz > 0.0:
        l_lo, l_hi = K.PRESENCE_LIFT_DB
        lift = min(l_lo + K.PRESENCE_LIFT_PER_DB * (d.x_excess_db - K.PRESENCE_MIN_EXCESS_DB), l_hi)
    return LowmidEqPlan(
        center_hz=center,
        q=q,
        static_db=static,
        dynamic_target_db=target,
        dynamic_range_db=target + K.LOWMID_DYNAMIC_HEADROOM_DB if target > 0.0 else 0.0,
        voice_body_hz=(K.LOWMID_EDGE_OVER_FLOOR * d.f0_p10_hz, d.f_floor_hz),
        presence_hz=d.presence_pocket_hz,
        presence_db=lift,
    )
