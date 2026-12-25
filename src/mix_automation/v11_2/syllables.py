"""Syllable segmentation on the unprocessed (reference) vocal timebase.

Spans are anchored on the validated v11 onset detector; nucleus, attack and rest regions are
derived from the importance-weighted auditory envelope with no fixed millisecond windows other
than the E-layer resolution constants.

``segment_syllables`` learns its thresholds from the whole input (M5, meters). ``segment_syllables_local`` (v11.3
``opus_local_ride``) takes every decision from the audio around it, so an excerpt and the whole song agree.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from scipy import signal

from mix_automation.v11.analyzer import detect_vocal_onsets
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import (
    ErbBank,
    _band_importance,
    activity_threshold_db,
    band_excitation,
    build_erb_bank,
    erb_bandwidth_hz,
    stft_power,
    to_db,
)

__all__ = [
    "LocalSyllableMap",
    "Syllable",
    "SyllableMap",
    "activity_threshold_db",
    "segment_syllables",
    "segment_syllables_local",
    "weighted_level_db",
]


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


# ---------------------------------------------------------------------------------------------
# v11.3: segmentation that does not depend on how much of the song it is given
# ---------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class LocalSyllableMap:
    syllables: tuple[Syllable, ...]
    levels_db: np.ndarray         # power mean over each nucleus
    frame_times_s: np.ndarray
    level_db: np.ndarray          # importance-weighted level curve
    floor_db: np.ndarray          # low percentile around each frame: the noise floor where the singing has rests

    @property
    def hop_s(self) -> float:
        return float(self.frame_times_s[1] - self.frame_times_s[0]) if self.frame_times_s.size > 1 else 0.0

    def noise_db(self, sung: np.ndarray) -> np.ndarray:
        """Local noise floor of the take, given which syllables are ``sung`` (the others are breaths and noise).

        Noise is there all the time, so it is no louder than the quiet moments of the passage (``floor_db``, which without a
        pause is soft singing) and no louder than the rests (which may hold nothing but breaths): the lower one counts.
        """
        rest = self.rest_frames(sung, self.frame_times_s)
        return np.minimum(self.floor_db, local_percentiles_db(self.level_db, self.hop_s, (K.LOCAL_FLOOR_PERCENTILE,), rest)[0])

    def rest_frames(self, sung: np.ndarray, times_s: np.ndarray) -> np.ndarray:
        """Which of the (rising) ``times_s`` lie at least REST_GUARD_S away from every ``sung`` syllable."""
        rest = np.ones(times_s.size, dtype=bool)
        for s, take in zip(self.syllables, sung, strict=True):
            if take:
                rest[np.searchsorted(times_s, s.onset_s - K.REST_GUARD_S) : np.searchsorted(times_s, s.end_s + K.REST_GUARD_S)] = False
        return rest


def _importance_fir(sr: int) -> np.ndarray:
    """Zero-phase filter whose output power is the SII-weighted level of ``weighted_level_db`` (one ERB around each bin)."""
    n_half = round(0.5 * K.STFT_WIN_S * sr)
    f = np.linspace(0.0, 0.5 * sr, 2 * n_half + 1)
    half = 0.5 * erb_bandwidth_hz(f)
    w = _band_importance(np.maximum(f - half, 1.0), f + half)
    return signal.firwin2(2 * n_half + 1, f, np.sqrt(w / float(np.max(w))), fs=sr)


def level_curve_db(x: np.ndarray, sr: int, win_s: float, hop: int) -> np.ndarray:
    """Hann-smoothed power of ``x`` (dB) at every ``hop``-th sample, centred on that sample."""
    n = 2 * round(0.5 * win_s * sr) + 1
    w = signal.windows.hann(n + 2)[1:-1]
    return to_db(signal.oaconvolve(x * x, w / float(np.sum(w)), mode="same")[::hop])


def local_percentiles_db(
    level_db: np.ndarray, hop_s: float, percentiles: tuple[float, ...], use: np.ndarray | None = None
) -> list[np.ndarray]:
    """Percentiles of the level within +/- LOCAL_WIN_S of every frame, over the frames in ``use`` that are not digital silence.

    Places without such frames take the value of their neighbours; without any at all the result is the silence floor.
    """
    dec = max(1, round(K.LOCAL_STAT_HOP_S / hop_s))
    v = level_db[::dec]
    sounding = v > float(to_db(0.0)) + 1.0
    if use is not None:
        sounding &= use[::dec]
    step = max(1, round(K.LOCAL_STEP_S / (hop_s * dec)))
    half = round(K.LOCAL_WIN_S / (hop_s * dec))
    centres: list[int] = []
    rows: list[np.ndarray] = []
    for c in range(0, v.size, step):
        a, b = max(0, c - half), c + half + 1
        near = v[a:b][sounding[a:b]]
        if near.size >= K.SIBILANT_MIN_FRAMES:
            centres.append(c * dec)
            rows.append(np.percentile(near, percentiles))
    if not rows:
        return [np.full(level_db.size, float(to_db(0.0))) for _ in percentiles]
    grid = np.arange(level_db.size)
    return [np.interp(grid, centres, col) for col in np.asarray(rows).T]


def _plateau(seg: np.ndarray) -> tuple[int, int, int]:
    """(first, peak, last) index of the contiguous run within PLATEAU_DROP_DB of the maximum."""
    pk = int(np.argmax(seg))
    under = np.flatnonzero(seg < seg[pk] - K.PLATEAU_DROP_DB)
    before, after = under[under < pk], under[under > pk]
    return (int(before[-1]) + 1 if before.size else 0), pk, (int(after[0]) - 1 if after.size else seg.size - 1)


def _rise_centres_s(fine_db: np.ndarray, peaks: np.ndarray, dt: float) -> np.ndarray:
    """Onset time of each novelty peak: centre of the (squared) level rises within half an ONSET_ENV_WIN_S around it.

    The steepest single rise, as the v11 detector takes it, jumps between glottal pulses: starting the same audio 3-9 ms
    later moved 49 % of the onsets by more than 1.5 ms (5 % by more than 23 ms). This centre: 1 %, with the same mean time.
    """
    half = round(0.5 * K.ONSET_ENV_WIN_S / dt)
    out = np.empty(peaks.size)
    for i, p in enumerate(peaks):
        a, b = max(0, p - half), min(fine_db.size, p + half + 1)
        seg = np.maximum(fine_db[a:b], float(np.max(fine_db[a:b])) - 2.0 * K.SII_AUDIBILITY_RANGE_DB)
        at = np.arange(a, b - 1) + 0.5
        weight = (np.maximum(np.diff(seg), 0.0) * np.cos(0.5 * np.pi * (at - p) / (half + 1))) ** 2
        total = float(np.sum(weight))
        out[i] = dt * (float(weight @ at) / total if total > 0.0 else float(p))
    return out


def segment_syllables_local(ref_mono: np.ndarray, sr: int) -> LocalSyllableMap:
    """Syllables from local evidence only: no statistic of the whole take, no dependence on its level or start sample.

    Onsets are the peaks of the rise of the ONSET_BAND_HZ level (at least a level JND within ONSET_LAG_S). A syllable lasts
    to the next onset, to the local gate, or to 2 * SII_AUDIBILITY_RANGE_DB under its own peak. Its nucleus ends before the
    ONSET_PRE_S + OPUS_RAMP_S ahead of the next onset, where a ride changes its gain.
    """
    x = np.asarray(ref_mono, dtype=np.float64)
    hop = max(1, round(K.LOCAL_ENV_HOP_S * sr))
    dt = hop / float(sr)
    level = level_curve_db(signal.oaconvolve(x, _importance_fir(sr), mode="same"), sr, K.STFT_WIN_S, hop)
    times = np.arange(level.size) * dt
    loud, floor = local_percentiles_db(level, dt, (K.LOCAL_LOUD_PERCENTILE, K.LOCAL_FLOOR_PERCENTILE))
    decay_db = 2.0 * K.SII_AUDIBILITY_RANGE_DB
    # Without a rest in the window the low percentile is soft singing, so it counts as noise only under the speech range
    gate = np.maximum(np.minimum(floor, loud - decay_db) + K.LOCAL_GATE_MARGIN_DB, loud - K.LOCAL_GATE_RANGE_DB)

    sos = signal.butter(2, K.ONSET_BAND_HZ, btype="bandpass", fs=sr, output="sos")
    band = level_curve_db(signal.sosfiltfilt(sos, x), sr, K.ONSET_ENV_WIN_S, hop)
    band = np.maximum(band, local_percentiles_db(band, dt, (K.LOCAL_LOUD_PERCENTILE,))[0] - K.LOCAL_GATE_RANGE_DB)
    lag = max(2, round(K.ONSET_LAG_S / dt))
    rise = np.zeros(band.size)
    rise[lag // 2 : band.size - (lag - lag // 2)] = band[lag:] - band[:-lag]
    peaks, _ = signal.find_peaks(rise, height=K.JND_LEVEL_DB, distance=max(1, round(K.ONSET_MIN_GAP_S / dt)))
    onsets = np.sort(_rise_centres_s(level_curve_db(x, sr, K.ENV_WIN_S, hop), peaks, dt))

    out: list[Syllable] = []
    levels: list[float] = []
    min_frames = round(K.MIN_SYLLABLE_S / dt)
    for i, t0 in enumerate(onsets):
        t_next = float(onsets[i + 1]) if i + 1 < onsets.size else x.size / float(sr)
        a, b = int(np.searchsorted(times, t0 + K.ONSET_MIN_S)), int(np.searchsorted(times, t_next))
        # A soft attack may still be under the gate: wait for it, but not longer than the shortest syllable
        above = np.flatnonzero(level[a : min(b, a + min_frames)] > gate[a : min(b, a + min_frames)])
        if above.size == 0:
            continue
        a += int(above[0])
        seg = level[a:b]
        over = np.flatnonzero((seg <= gate[a:b]) | (seg < np.maximum.accumulate(seg) - decay_db))
        end = a + int(over[0]) if over.size else b
        t_end = min(end * dt, t_next)
        core = min(end, int(np.searchsorted(times, t_next - K.ONSET_PRE_S - K.OPUS_RAMP_S)))
        if t_end - t0 < K.MIN_SYLLABLE_S or core <= a:
            continue
        lo, pk, hi = _plateau(level[a:core])
        start = float(times[a + lo])
        out.append(
            Syllable(
                onset_s=float(t0),
                attack_end_s=max(float(t0) + K.ONSET_MIN_S, start),
                nucleus_start_s=start,
                nucleus_end_s=float(times[a + hi]),
                peak_s=float(times[a + pk]),
                end_s=float(t_end),
            )
        )
        levels.append(float(to_db(np.mean(10.0 ** (level[a + lo : a + hi + 1] / 10.0)))))
    return LocalSyllableMap(tuple(out), np.asarray(levels), times, level, floor)
