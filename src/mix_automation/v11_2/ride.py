"""Pre-compression syllable ride (v11.2 M5).

Each sung syllable is moved toward the typical level of its phrase by one gain that is constant
over the whole syllable (attack and vowel alike), so the consonant / vowel balance K is untouched
by construction. Gains change only between syllables (linear-in-dB ramps inside the gaps) and
return to 0 dB in rests between phrases, so breaths and room noise in rests are not lifted.

Phrases are split where the inter-syllable gap belongs to the long class of an Otsu split of the
log gap durations (rests vs within-phrase gaps), accepted only when cleanly bimodal. Only voiced
syllables are moved (breaths and noise are aperiodic), and no lift may bring the take's noise floor
within the SII range of the phrase's typical word level.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import activity_threshold_db, to_db
from mix_automation.v11_2.syllables import Syllable, SyllableMap, segment_syllables


@dataclass(frozen=True)
class RidePlan:
    strength: float
    times_s: np.ndarray            # breakpoints of the piecewise-linear gain curve
    gains_db: np.ndarray
    syllable_gains_db: np.ndarray  # one gain per scored syllable
    phrase_ids: np.ndarray
    phrase_gap_s: float
    stats: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "strength": self.strength,
            "phrase_gap_s": round(self.phrase_gap_s, K.REPORT_DECIMALS),
            "points_s_db": [
                [round(float(t), K.REPORT_DECIMALS), round(float(g), K.REPORT_DECIMALS)]
                for t, g in zip(self.times_s, self.gains_db, strict=True)
            ],
            "stats": self.stats,
        }


def _syllable_levels_db(sm: SyllableMap) -> np.ndarray:
    t = sm.frame_times_s
    out = np.full(len(sm.syllables), np.nan)
    for i, s in enumerate(sm.syllables):
        idx = np.flatnonzero((t >= s.nucleus_start_s) & (t <= s.nucleus_end_s))
        if idx.size:
            out[i] = float(to_db(np.mean(10.0 ** (sm.level_db[idx] / 10.0))))
    return out


def nucleus_periodicity(x: np.ndarray, sr: int, syl: Syllable) -> float:
    """1 - min cumulative-mean-normalised difference (YIN) over the sung F0 range on the vowel nucleus."""
    win = max(round(K.YIN_WIN_S * sr), round((syl.nucleus_end_s - syl.nucleus_start_s) * sr))
    centre = round(0.5 * (syl.nucleus_start_s + syl.nucleus_end_s) * sr)
    a = max(0, centre - win // 2)
    seg = x[a : a + win]
    tau_min = max(2, int(np.floor(sr / K.SINGING_F0_MAX_HZ)))
    tau_max = int(np.ceil(sr / K.SINGING_F0_MIN_HZ))
    n = seg.size - tau_max
    if n <= tau_max:
        return 0.0
    seg = seg - float(np.mean(seg))
    taus = np.arange(1, tau_max + 1)
    d = np.asarray([float(np.sum((seg[:n] - seg[t : t + n]) ** 2)) for t in taus])
    cum = np.cumsum(d) / taus
    dn = d / np.maximum(cum, K.EPS_POWER)
    return float(1.0 - np.min(dn[tau_min - 1 :]))


def phrase_gap_threshold_s(gaps_s: np.ndarray) -> float:
    """Gap length separating within-phrase gaps from rests (Otsu split of log durations).

    Only a cleanly bimodal split counts (Ashman's D >= ASHMAN_D_MIN); otherwise there are no rests
    inside the excerpt and +inf is returned (one phrase).
    """
    g = np.asarray(gaps_s, dtype=np.float64)
    lg = np.log(g[g > 0.0])
    if lg.size < K.MIN_SCORED_SYLLABLES:
        return float("inf")
    thr = activity_threshold_db(lg)
    lo, hi = lg[lg <= thr], lg[lg > thr]
    if lo.size < SECOND_CLASS_MIN or hi.size < SECOND_CLASS_MIN:
        return float("inf")
    spread = np.sqrt(float(np.var(lo)) + float(np.var(hi)))
    d = np.sqrt(2.0) * abs(float(np.mean(hi)) - float(np.mean(lo))) / max(spread, K.EPS_POWER)
    return float(np.exp(thr)) if d >= K.ASHMAN_D_MIN else float("inf")


SECOND_CLASS_MIN = 2


def plan_syllable_ride(x: np.ndarray, sr: int, strength: float, syl_map: SyllableMap | None = None) -> RidePlan:
    """Ride gains that remove ``strength`` (0..1) of each syllable's deviation from its phrase median."""
    sm = syl_map or segment_syllables(np.asarray(x, dtype=np.float64), sr)
    syl = sm.syllables
    lv = _syllable_levels_db(sm)
    keep = np.isfinite(lv)
    syl = tuple(s for s, k in zip(syl, keep, strict=True) if k)
    lv = lv[keep]
    empty = RidePlan(strength, np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=int), 0.0, {"n_syllables": 0})
    if len(syl) < K.MIN_SCORED_SYLLABLES or strength <= 0.0:
        return empty
    gaps = np.asarray([syl[i + 1].onset_s - syl[i].end_s for i in range(len(syl) - 1)])
    gap_thr = phrase_gap_threshold_s(gaps)
    phrase = np.zeros(len(syl), dtype=int)
    for i, gp in enumerate(gaps):
        phrase[i + 1] = phrase[i] + int(gp > gap_thr)
    dev = np.zeros(len(syl))
    med = np.zeros(len(syl))
    for p in np.unique(phrase):
        sel = phrase == p
        med[sel] = float(np.median(lv[sel]))
        dev[sel] = lv[sel] - med[sel]
    xs = np.asarray(x, dtype=np.float64)
    voiced = np.asarray([nucleus_periodicity(xs, sr, s) >= K.YIN_MIN_PERIODICITY for s in syl])
    # Lifting also lifts the take's noise floor inside the syllable: keep it at least the SII range under
    # the phrase's typical word level.
    max_lift = (med - sm.activity_threshold_db) - K.SII_AUDIBILITY_RANGE_DB
    gains = np.where(voiced, np.minimum(-float(strength) * dev, np.maximum(max_lift, 0.0)), 0.0)

    # Breakpoints: hold each syllable's gain from just before its attack to its end; ramp in the gaps;
    # return to 0 dB inside rests (gaps longer than the phrase threshold).
    pts: list[tuple[float, float]] = []
    for i, s in enumerate(syl):
        a0 = s.onset_s - K.ONSET_PRE_S
        if i == 0 or phrase[i] != phrase[i - 1]:
            pts.append((a0 - K.ONSET_MIN_S, 0.0))
        pts.append((a0, float(gains[i])))
        pts.append((s.end_s, float(gains[i])))
        last_in_phrase = i + 1 == len(syl) or phrase[i + 1] != phrase[i]
        if last_in_phrase:
            pts.append((s.end_s + K.ONSET_MIN_S, 0.0))
    pts.sort(key=lambda p: p[0])
    t = np.asarray([p[0] for p in pts])
    g = np.asarray([p[1] for p in pts])
    order = np.argsort(t, kind="stable")
    t, g = t[order], g[order]
    t = np.maximum.accumulate(t)  # overlapping spans (very short gaps) collapse into steps at the boundary

    lifted = gains[gains > 0.0]
    stats = {
        "n_syllables": len(syl),
        "n_phrases": int(np.unique(phrase).size),
        "n_unvoiced_untouched": int(np.count_nonzero(~voiced)),
        "gain_p10_db": round(float(np.percentile(gains, K.ROBUST_LOW_PERCENTILE)), K.REPORT_DECIMALS),
        "gain_p90_db": round(float(np.percentile(gains, K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE)), K.REPORT_DECIMALS),
        "max_lift_db": round(float(np.max(lifted)) if lifted.size else 0.0, K.REPORT_DECIMALS),
        "syllable_spread_before_db": round(float(np.percentile(lv, K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE) - np.percentile(lv, K.ROBUST_LOW_PERCENTILE)), K.REPORT_DECIMALS),
        "syllable_spread_after_db": round(float(np.percentile(lv + gains, K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE) - np.percentile(lv + gains, K.ROBUST_LOW_PERCENTILE)), K.REPORT_DECIMALS),
    }
    return RidePlan(float(strength), t, g, gains, phrase, gap_thr, stats)


def ride_curve_db(plan: RidePlan, n: int, sr: int) -> np.ndarray:
    if plan.times_s.size == 0:
        return np.zeros(n)
    ts = np.arange(n) / float(sr)
    return np.interp(ts, plan.times_s, plan.gains_db, left=0.0, right=0.0)


def ride_automation_points(times_s: np.ndarray, gains_db: np.ndarray) -> list[tuple[float, float]]:
    """Ride breakpoints as Studio One volume points: the same curve, but playable exactly as drawn.

    Times start at 0 and strictly increase (a jump becomes a ramp of ENV_POINT_MIN_DT_S), points that change nothing
    (RIDE_SIMPLIFY_TOL_DB) are removed, and steep ramps are split into steps of at most ENV_MAX_STEP_DB. The render
    evaluates these rounded points, so it and the exported lane are one curve.
    """
    from mix_automation.v9.s1_automation import _rdp_indices

    t = np.asarray(times_s, dtype=np.float64)
    g = np.asarray(gains_db, dtype=np.float64)
    if t.size == 0:
        return []
    if t[0] < 0.0:
        g0 = float(np.interp(0.0, t, g))
        g, t = np.concatenate([[g0], g[t > 0.0]]), np.concatenate([[0.0], t[t > 0.0]])
    t = t.copy()
    for i in range(1, t.size):
        t[i] = max(t[i], t[i - 1] + K.ENV_POINT_MIN_DT_S)
    keep = _rdp_indices(t, g, K.RIDE_SIMPLIFY_TOL_DB)
    t, g = t[keep], g[keep]
    pts = [(float(t[0]), float(g[0]))]
    for i in range(1, t.size):
        n = max(1, int(np.ceil(abs(g[i] - g[i - 1]) / K.ENV_MAX_STEP_DB)))
        for k in range(1, n + 1):
            share = k / n
            pts.append((float(t[i - 1] + share * (t[i] - t[i - 1])), float(g[i - 1] + share * (g[i] - g[i - 1]))))
    return [(round(a, K.ENV_TIME_DECIMALS), round(b, K.ENV_GAIN_DECIMALS)) for a, b in pts]


def raw_track_trim_db(points: list[tuple[float, float]]) -> float:
    """Gain (dB, >= 0) that has to sit in the Vocal Raw WAV instead of its fader lane.

    The lane carries ride + the pan-law compensation of a mono track feeding the stereo Vocal Lead bus, and a Studio
    One fader ends at S1_FADER_MAX_DB.
    """
    top = max((g for _t, g in points), default=0.0)
    return max(0.0, top - K.S1_MONO_TO_STEREO_PAN_DB - K.S1_FADER_MAX_DB)


def raw_track_lane_db(points: list[tuple[float, float]], trim_db: float) -> list[tuple[float, float]]:
    """Volume lane of the Vocal Raw track: ride + pan-law compensation - the trim already in the WAV."""
    return [(t, g - K.S1_MONO_TO_STEREO_PAN_DB - trim_db) for t, g in points]


def apply_ride(x: np.ndarray, sr: int, plan: RidePlan) -> np.ndarray:
    xs = np.asarray(x, dtype=np.float64)
    return (xs * 10.0 ** (ride_curve_db(plan, xs.size, sr) / 20.0)).astype(np.float32)
