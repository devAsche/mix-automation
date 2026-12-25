"""Pre-compression syllable ride (v11.2 M5).

Each sung syllable is moved toward the typical level of its phrase by one gain that is constant
over the whole syllable (attack and vowel alike), so the consonant / vowel balance K is untouched
by construction. Gains change only between syllables (linear-in-dB ramps inside the gaps) and
return to 0 dB in rests between phrases, so breaths and room noise in rests are not lifted.

Phrases are split where the inter-syllable gap belongs to the long class of an Otsu split of the
log gap durations (rests vs within-phrase gaps), accepted only when cleanly bimodal. Only voiced
syllables are moved (breaths and noise are aperiodic), and no lift may bring the take's noise floor
within the SII range of the phrase's typical word level.

``plan_syllable_ride`` is the judged M5 planner and stays as it is. ``plan_local_syllable_ride`` (v11.3
``opus_local_ride``) corrects two defects of it: its thresholds depended on how much of the song it was given
(docs/V11_3_PLAN.md 1.1), and sorting its breakpoints swapped the gains of syllables less than ONSET_PRE_S apart.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import activity_threshold_db, to_db
from mix_automation.v11_2.syllables import (
    LocalSyllableMap,
    Syllable,
    SyllableMap,
    segment_syllables,
    segment_syllables_local,
)


@dataclass(frozen=True)
class RidePlan:
    strength: float
    times_s: np.ndarray            # breakpoints of the piecewise-linear gain curve
    gains_db: np.ndarray
    syllable_gains_db: np.ndarray  # one gain per scored syllable
    phrase_ids: np.ndarray
    phrase_gap_s: float
    stats: dict[str, Any] = field(default_factory=dict)
    syllables: tuple[Syllable, ...] = ()  # the syllables of syllable_gains_db (local planner only)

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


# ---------------------------------------------------------------------------------------------
# v11.3 opus_local_ride
# ---------------------------------------------------------------------------------------------
def breath_gap_s(tempo_bpm: float) -> float:
    """Shortest pause between two sung syllables that counts as a rest."""
    return max(K.OPUS_MIN_BREATH_GAP_S, K.OPUS_BREATH_BEATS * K.SECONDS_PER_MINUTE / max(tempo_bpm, K.TEMPO_MIN_BPM))


def soft_limit_db(gain_db: np.ndarray, limit_db: np.ndarray) -> np.ndarray:
    """Gains unchanged up to OPUS_SOFT_LIMIT_KNEE of the limit, then bending into it (tanh); the sign is kept."""
    limit = np.maximum(limit_db, K.EPS_POWER)
    knee = K.OPUS_SOFT_LIMIT_KNEE * limit
    size = np.abs(gain_db)
    bent = knee + (limit - knee) * np.tanh((size - knee) / (limit - knee))
    return np.sign(gain_db) * np.where(size <= knee, size, bent)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    """Median interpolated between neighbouring values, so it moves smoothly with the weights."""
    order = np.argsort(values, kind="stable")
    w = weights[order]
    return float(np.interp(0.5, (np.cumsum(w) - 0.5 * w) / float(np.sum(w)), values[order]))


def local_reference_db(centres_s: np.ndarray, levels_db: np.ndarray, weights: np.ndarray, span_s: float) -> np.ndarray:
    """Typical level around each syllable: median of the syllables within ``span_s``, Hann-weighted by distance."""
    out = np.empty(centres_s.size)
    for i, c in enumerate(centres_s):
        off = np.abs(centres_s - c) / span_s
        near = off < 0.5
        out[i] = _weighted_median(levels_db[near], weights[near] * np.cos(np.pi * off[near]) ** 2)
    return out


def syllable_voicing(x: np.ndarray, sr: int, syllables: tuple[Syllable, ...]) -> np.ndarray:
    """0 for breaths and noise, 1 for clearly sung syllables, in between a share of the ride."""
    per = np.asarray([nucleus_periodicity(x, sr, s) for s in syllables])
    return np.clip((per - K.YIN_MIN_PERIODICITY) / ((1.0 - K.YIN_THRESHOLD) - K.YIN_MIN_PERIODICITY), 0.0, 1.0)


def _monotone_breakpoints(
    spans: list[tuple[float, float]], gains: list[float], opens: list[bool], closes: list[bool]
) -> tuple[np.ndarray, np.ndarray]:
    """Breakpoints with strictly rising times: each syllable holds its gain from ONSET_PRE_S before its onset.

    Inside a phrase the change to the next gain ends where the next syllable starts. It fills the pause, or the last
    OPUS_RAMP_S of the earlier syllable when there is none. Next to a rest the curve goes to 0 dB.
    """
    pts: list[tuple[float, float]] = []
    for i, ((onset, end), g) in enumerate(zip(spans, gains, strict=True)):
        start = onset - K.ONSET_PRE_S
        if opens[i]:
            pts.append((start - K.OPUS_RAMP_S, 0.0))
        pts.append((start, g))
        if closes[i]:
            pts += [(end, g), (end + K.OPUS_RELEASE_S, 0.0)]
        else:
            pts.append((min(end, spans[i + 1][0] - K.ONSET_PRE_S - K.OPUS_RAMP_S), g))
    t, g_db = np.asarray(pts, dtype=np.float64).T
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("ride breakpoints must have strictly rising times")
    return t, g_db


def plan_local_syllable_ride(
    x: np.ndarray, sr: int, strength: float, tempo_bpm: float, syl_map: LocalSyllableMap | None = None
) -> RidePlan:
    """Ride toward the typical level around each syllable, decided from the audio nearby only.

    Lifts stay under OPUS_MAX_RIDE_LIFT_DB and keep the noise of the take SII_AUDIBILITY_RANGE_DB below the typical level;
    cuts stay under OPUS_MAX_RIDE_CUT_DB. Aperiodic pieces (breaths, unvoiced consonants) inside a phrase are never lifted:
    they follow their sung neighbours down, but not up. Rests get 0 dB.
    """
    xs = np.asarray(x, dtype=np.float64)
    gap_thr = breath_gap_s(tempo_bpm)
    empty = RidePlan(float(strength), np.zeros(0), np.zeros(0), np.zeros(0), np.zeros(0, dtype=int), gap_thr, {"n_syllables": 0})
    if strength <= 0.0:
        return empty
    sm = syl_map or segment_syllables_local(xs, sr)
    voicing = syllable_voicing(xs, sr, sm.syllables)
    sung = np.flatnonzero(voicing > 0.0)
    if sung.size < K.MIN_SCORED_SYLLABLES:
        return empty
    syl = tuple(sm.syllables[i] for i in sung)
    lv, voiced = sm.levels_db[sung], voicing[sung]
    onset, end = np.asarray([s.onset_s for s in syl]), np.asarray([s.end_s for s in syl])
    rest_after = np.append(onset[1:] - end[:-1] > gap_thr, True)
    phrase = np.concatenate([[0], np.cumsum(rest_after[:-1])]).astype(int)

    bar_s = K.BEATS_PER_BAR * K.SECONDS_PER_MINUTE / max(tempo_bpm, K.TEMPO_MIN_BPM)
    typical = local_reference_db(0.5 * (onset + end), lv, voiced, K.OPUS_REF_SPAN_BARS * bar_s)
    noise = np.interp([s.peak_s for s in syl], sm.frame_times_s, sm.noise_db(voicing > 0.0))
    max_lift = np.clip(typical - noise - K.SII_AUDIBILITY_RANGE_DB, 0.0, K.OPUS_MAX_RIDE_LIFT_DB)
    wanted = float(strength) * (typical - lv)
    full = soft_limit_db(wanted, np.where(wanted > 0.0, max_lift, K.OPUS_MAX_RIDE_CUT_DB))

    spans: list[tuple[float, float]] = []
    gains: list[float] = []
    opens: list[bool] = []
    closes: list[bool] = []
    own = np.empty(sung.size)
    for k, i in enumerate(sung):
        neighbours = [full[j] for j, joined in ((k - 1, k > 0 and not rest_after[k - 1]), (k + 1, not rest_after[k])) if joined]
        own[k] = voiced[k] * full[k] + (1.0 - voiced[k]) * min(0.0, float(np.mean(neighbours)) if neighbours else 0.0)
        spans.append((onset[k], end[k]))
        gains.append(float(own[k]))
        opens.append(k == 0 or bool(rest_after[k - 1]))
        closes.append(bool(rest_after[k]))
        if not rest_after[k]:
            for s in sm.syllables[i + 1 : sung[k + 1]]:  # aperiodic pieces between two sung syllables of one phrase
                share = (s.onset_s - end[k]) / max(onset[k + 1] - end[k], K.EPS_POWER)
                spans.append((s.onset_s, s.end_s))
                gains.append(min(0.0, float(full[k] + np.clip(share, 0.0, 1.0) * (full[k + 1] - full[k]))))
                opens.append(False)
                closes.append(False)
    t, g = _monotone_breakpoints(spans, gains, opens, closes)

    def _spread(v: np.ndarray) -> float:
        return float(np.percentile(v, K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE) - np.percentile(v, K.ROBUST_LOW_PERCENTILE))

    stats = {
        "planner": "opus_local_ride",
        "n_syllables": len(syl),
        "n_phrases": int(phrase[-1]) + 1,
        "n_unvoiced_untouched": len(sm.syllables) - len(syl),
        "gain_p10_db": round(float(np.percentile(own, K.ROBUST_LOW_PERCENTILE)), K.REPORT_DECIMALS),
        "gain_p90_db": round(float(np.percentile(own, K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE)), K.REPORT_DECIMALS),
        "max_lift_db": round(max(0.0, float(np.max(own))), K.REPORT_DECIMALS),
        "max_cut_db": round(max(0.0, -float(np.min(own))), K.REPORT_DECIMALS),
        "syllable_spread_before_db": round(_spread(lv), K.REPORT_DECIMALS),
        "syllable_spread_after_db": round(_spread(lv + own), K.REPORT_DECIMALS),
    }
    return RidePlan(float(strength), t, g, own, phrase, gap_thr, stats, syl)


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
