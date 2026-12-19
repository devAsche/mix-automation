"""Syllable segmentation on the unprocessed (reference) vocal timebase.

Spans are anchored on the validated v11 onset detector; nucleus, attack and rest regions are
derived from the importance-weighted auditory envelope with no fixed millisecond windows other
than the E-layer resolution constants.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mix_automation.v11.analyzer import detect_vocal_onsets
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import (
    ErbBank,
    band_excitation,
    build_erb_bank,
    stft_power,
    to_db,
)


@dataclass(frozen=True)
class Syllable:
    onset_s: float
    attack_end_s: float      # end of the onset (consonant / attack) window
    nucleus_start_s: float
    nucleus_end_s: float
    peak_s: float
    end_s: float


@dataclass(frozen=True)
class SyllableMap:
    syllables: tuple[Syllable, ...]
    frame_times_s: np.ndarray
    level_db: np.ndarray          # importance-weighted envelope of the reference (dB per STFT frame)
    activity_threshold_db: float
    rest_frames: np.ndarray       # frames far from any syllable span and below the activity threshold

    def frames_in(self, t0: float, t1: float, lag_s: float = 0.0) -> np.ndarray:
        """Indices of STFT frames whose centre lies in [t0, t1) shifted by ``lag_s``."""
        ft = self.frame_times_s
        return np.flatnonzero((ft >= t0 + lag_s) & (ft < t1 + lag_s))


def activity_threshold_db(level_db: np.ndarray) -> float:
    """Exact Otsu split of frame levels (dB) into a quiet class and a singing class.

    Frames at the digital-silence floor are excluded so they cannot pull the split down.
    """
    v = np.asarray(level_db, dtype=np.float64).ravel()
    floor_db = float(to_db(0.0))
    v = np.sort(v[np.isfinite(v) & (v > floor_db)])
    if v.size < 2:
        return floor_db
    n = v.size
    csum = np.cumsum(v)
    k = np.arange(1, n)
    w0 = k / float(n)
    w1 = 1.0 - w0
    mu0 = csum[:-1] / k
    mu1 = (csum[-1] - csum[:-1]) / (n - k)
    between = w0 * w1 * (mu0 - mu1) ** 2
    best = int(np.argmax(between))
    return float(0.5 * (v[best] + v[best + 1]))


def weighted_level_db(excitation: np.ndarray, bank: ErbBank) -> np.ndarray:
    """SII-importance-weighted level per frame (dB)."""
    return to_db(bank.importance @ excitation)


def segment_syllables(ref_mono: np.ndarray, sr: int) -> SyllableMap:
    x = np.asarray(ref_mono, dtype=np.float64)
    freqs, times, power = stft_power(x, sr)
    bank = build_erb_bank(freqs, sr)
    lvl = weighted_level_db(band_excitation(power, bank), bank)
    thr = activity_threshold_db(lvl)
    active = lvl > thr
    onsets = np.sort(np.asarray(detect_vocal_onsets(x, sr), dtype=np.float64))
    t_end_sig = x.size / float(sr)

    out: list[Syllable] = []
    spans: list[tuple[float, float]] = []
    for i, t0 in enumerate(onsets):
        t_next = float(onsets[i + 1]) if i + 1 < onsets.size else t_end_sig
        f_start = int(np.searchsorted(times, t0 + K.ONSET_MIN_S))
        f_next = int(np.searchsorted(times, t_next))
        if f_start >= f_next:
            continue
        inactive = np.flatnonzero(~active[f_start:f_next])
        f_end = f_start + int(inactive[0]) if inactive.size else f_next
        end_s = float(times[f_end]) if f_end < times.size else t_end_sig
        end_s = min(end_s, t_next)
        if end_s - t0 < K.MIN_SYLLABLE_S or f_end <= f_start:
            continue
        seg = lvl[f_start:f_end]
        pk = int(np.argmax(seg))
        if seg[pk] <= thr:
            continue
        floor_db = seg[pk] - K.PLATEAU_DROP_DB
        lo = pk
        while lo - 1 >= 0 and seg[lo - 1] >= floor_db:
            lo -= 1
        hi = pk
        while hi + 1 < seg.size and seg[hi + 1] >= floor_db:
            hi += 1
        nuc_start = float(times[f_start + lo])
        nuc_end = float(times[f_start + hi])
        attack_end = max(float(t0) + K.ONSET_MIN_S, nuc_start)
        out.append(
            Syllable(
                onset_s=float(t0),
                attack_end_s=attack_end,
                nucleus_start_s=nuc_start,
                nucleus_end_s=max(nuc_end, nuc_start),
                peak_s=float(times[f_start + pk]),
                end_s=end_s,
            )
        )
        spans.append((float(t0) - K.ONSET_PRE_S, end_s))

    near = np.zeros(times.size, dtype=bool)
    for a, b in spans:
        near |= (times >= a - K.REST_GUARD_S) & (times < b + K.REST_GUARD_S)
    rest = (~active) & (~near)
    return SyllableMap(
        syllables=tuple(out),
        frame_times_s=times,
        level_db=lvl,
        activity_threshold_db=thr,
        rest_frames=rest,
    )
