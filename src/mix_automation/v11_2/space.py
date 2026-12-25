"""Space sends and section-following of the lead (v11.3 ``space_diffuse_match_v2``).

- ``space_send_corrections``: what the v11 send levels leave out. A bright tail is heard as wetter than a warm one of the
  same level, a take that already carries a room needs less added room, and a tucked voice sits better on early reflections.
- ``distance_automation_db``: the lead's volume lane. It follows voice-over-backing per bar instead of per 0.8 s, takes the
  main arrangement as its reference, never lifts the voice in a breakdown, and bends into its limit instead of hitting it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from scipy import signal

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import to_db
from mix_automation.v11_2.syllables import LocalSyllableMap, level_curve_db


# ---------------------------------------------------------------------------------------------
# Sends
# ---------------------------------------------------------------------------------------------
def recorded_decay_db_per_s(sm: LocalSyllableMap, voicing: np.ndarray) -> float:
    """How fast the take dies away after sung syllables that are followed by a rest (0 = not measurable).

    A room sets the fastest decay a take can show, whatever the singer does, so the fastest quarter of the releases is used:
    with a room of RT60 = 0.6 s added to three dry takes it gives 104-145 dB/s, the room's own rate being 60 / 0.6 = 100.
    """
    t, level = sm.frame_times_s, sm.level_db
    if t.size < 2:
        return 0.0
    dt = sm.hop_s
    top, bottom = K.ROOM_RELEASE_RANGE_DB
    rates: list[float] = []
    for i, s in enumerate(sm.syllables):
        t_next = sm.syllables[i + 1].onset_s if i + 1 < len(sm.syllables) else float(t[-1])
        if voicing[i] < 0.5 or t_next - s.nucleus_end_s < K.ROOM_RELEASE_MIN_S:
            continue
        a, b = round(s.nucleus_end_s / dt), round((t_next - 2.0 * K.ONSET_MIN_S) / dt)
        seg = level[a:b]
        ref = float(sm.levels_db[i])
        started = np.flatnonzero(seg < ref - top)
        if started.size == 0:
            continue
        ended = np.flatnonzero(seg < max(ref - bottom, float(sm.floor_db[a]) + K.LOCAL_GATE_MARGIN_DB))
        i0, i1 = int(started[0]), int(ended[0]) if ended.size else seg.size
        if (i1 - i0) * dt < K.ONSET_PRE_S or seg[i0] - seg[i1 - 1] < 0.5 * (bottom - top):
            continue
        rates.append(-float(np.polyfit(t[a + i0 : a + i1], seg[i0:i1], 1)[0]))
    if len(rates) < K.MIN_SCORED_SYLLABLES:
        return 0.0
    return round(float(np.percentile(rates, K.ROOM_RELEASE_PERCENTILE)), K.REPORT_DECIMALS)


@dataclass(frozen=True)
class SendCorrections:
    room_db: float
    plate_db: float
    delay_db: float
    parts: dict[str, float] = field(default_factory=dict)


def space_send_corrections(
    *, plate_lpf_hz: float, decay_db_per_s: float, depth_offset_db: float, packing_density: float
) -> SendCorrections:
    """Gains (dB) to add to the planned room / plate / delay sends (``decay_db_per_s``: ``recorded_decay_db_per_s``)."""
    bright = -K.SPACE_BRIGHT_COMP_DB_PER_OCT * float(np.log2(plate_lpf_hz / K.SPACE_REF_LPF_HZ))
    taken = 0.0
    if decay_db_per_s > 0.0:
        dry_s, roomy_s = K.ROOM_BUDGET_RT60_S
        rt60 = K.RT60_DECAY_DB / decay_db_per_s
        taken = K.ROOM_BUDGET_MAX_DB * float(np.clip((rt60 - dry_s) / (roomy_s - dry_s), 0.0, 1.0))
    centre, half = K.SPACE_MODERATE_DENSITY
    moderate = max(0.0, 1.0 - abs(packing_density - centre) / half)
    tucked = float(np.clip(-depth_offset_db / K.SPACE_TUCK_FULL_DB, 0.0, 1.0))
    early = K.SPACE_EARLY_LEAN_DB * max(moderate, tucked)
    return SendCorrections(
        room_db=early - taken,
        plate_db=bright - taken,
        delay_db=bright,
        parts={"brightness_db": bright, "recorded_room_db": -taken, "early_reflections_db": early},
    )


# ---------------------------------------------------------------------------------------------
# Lead volume lane
# ---------------------------------------------------------------------------------------------
def distance_slew_db_per_s(tempo_bpm: float) -> float:
    return K.DISTANCE_SLEW_DB_PER_BEAT * max(tempo_bpm, K.TEMPO_MIN_BPM) / K.SECONDS_PER_MINUTE


@dataclass(frozen=True)
class DistanceAutomation:
    values_db: np.ndarray          # one value every hop_s, first at 0 s
    hop_s: float
    stats: dict[str, Any] = field(default_factory=dict)


def _core_frames(mono: np.ndarray, sr: int, hop: int) -> np.ndarray:
    """Power of the vocal mid core at every ``hop``-th sample."""
    sos = signal.butter(2, K.DISTANCE_CORE_HZ, btype="bandpass", fs=sr, output="sos")
    y = signal.sosfiltfilt(sos, np.asarray(mono, dtype=np.float64))
    return 10.0 ** (level_curve_db(y, sr, 2.0 * hop / float(sr), hop) / 10.0)


def distance_automation_db(
    vocal_mono: np.ndarray,
    backing_mono: np.ndarray,
    sr: int,
    *,
    tempo_bpm: float,
    follow: float,
    max_abs_db: float,
    max_slew_db_per_s: float,
) -> DistanceAutomation:
    """Slow gain of the lead that evens out voice-over-backing between sections.

    ``follow`` is the share of a deviation from the main arrangement that is corrected. In a breakdown (backing more than
    BREAKDOWN_DROP_DB under the main arrangement) lifts fade out and the correction downwards grows to BREAKDOWN_FOLLOW.
    """
    hop = max(1, round(K.DISTANCE_HOP_S * sr))
    hop_s = hop / float(sr)
    bar_s = K.BEATS_PER_BAR * K.SECONDS_PER_MINUTE / max(tempo_bpm, K.TEMPO_MIN_BPM)
    n = min(vocal_mono.size, backing_mono.size)
    pv, pb = _core_frames(vocal_mono[:n], sr, hop), _core_frames(backing_mono[:n], sr, hop)
    level = to_db(pv)
    sung = (pv > K.EPS_POWER) & (level > float(np.percentile(level, K.LOCAL_LOUD_PERCENTILE)) - 2.0 * K.SII_AUDIBILITY_RANGE_DB)
    zero = np.zeros(level.size)
    if int(np.count_nonzero(sung)) < K.SIBILANT_MIN_FRAMES or not np.any(pb > K.EPS_POWER):
        return DistanceAutomation(zero, hop_s, {"skipped": "no voice or no backing"})

    lo, hi = K.DISTANCE_WIN_S
    win = 2 * round(0.5 * float(np.clip(bar_s, lo, hi)) / hop_s) + 1
    hann = signal.windows.hann(win + 2)[1:-1]

    def per_bar(x: np.ndarray) -> np.ndarray:
        return np.convolve(np.pad(x, win // 2), hann, mode="valid")

    weight = per_bar(sung.astype(np.float64))
    known = weight >= K.DISTANCE_MIN_SUNG_SHARE * float(np.sum(hann))
    if not np.any(known & sung):
        return DistanceAutomation(zero, hop_s, {"skipped": "no sung bar"})
    voice = to_db(per_bar(pv * sung) / np.maximum(weight, K.EPS_POWER))
    backing = to_db(per_bar(pb) / per_bar(np.ones(level.size)))
    forward = voice - backing

    sung = sung & known
    main_level = float(np.percentile(backing[sung], K.MAIN_ARRANGEMENT_PERCENTILE))
    below_main = main_level - backing
    main = sung & (below_main <= K.BREAKDOWN_DROP_DB)
    centre = float(np.median(forward[main]))
    breakdown = np.clip((below_main - K.BREAKDOWN_DROP_DB) / K.BREAKDOWN_FADE_DB, 0.0, 1.0)
    deviation = forward - centre
    share = np.where(deviation < 0.0, follow * (1.0 - breakdown), follow + breakdown * max(0.0, K.BREAKDOWN_FOLLOW - follow))
    target = max_abs_db * np.tanh(-share * deviation / max_abs_db)
    # Pauses take the straight line between their neighbours: a phrase starts at its own level instead of coming from 0 dB
    grid = np.arange(level.size)
    target = np.interp(grid, grid[known], target[known])

    step = max_slew_db_per_s * hop_s
    out = target.copy()
    for i in range(1, out.size):
        out[i] = out[i - 1] + np.clip(target[i] - out[i - 1], -step, step)

    r = K.REPORT_DECIMALS
    quiet = sung & (breakdown > 0.0)
    stats = {
        "window_s": round(win * hop_s, r),
        "slew_db_per_s": round(max_slew_db_per_s, r),
        "main_share_of_singing": round(float(np.count_nonzero(main) / np.count_nonzero(sung)), r),
        "automation_main_db": round(float(np.mean(out[main])), r),
        "automation_breakdown_db": round(float(np.mean(out[quiet])), r) if np.any(quiet) else None,
        "voice_over_backing_breakdown_vs_main_db": (
            round(float(np.median((forward + out)[quiet]) - np.median((forward + out)[main])), r) if np.any(quiet) else None
        ),
        "largest_share_of_limit": round(float(np.max(np.abs(out))) / max_abs_db, r),
    }
    return DistanceAutomation(out, hop_s, stats)
