"""v11.3 stage 2 (Track O): local syllable ride, low-mid excess EQ, space sends and distance lane.

No plugin is loaded: synthetic signals, the stand-ins of ``s1_song_player`` and read-only checks on the local raw takes.
"""

from __future__ import annotations

from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from mix_automation.v11 import dsp_core, planner
from mix_automation.v11.analyzer import diagnose_song
from mix_automation.v11.models import (
    V11_3_PENDING_FLAGS,
    DistanceCueWeights,
    LowmidSnrDiagnosis,
    SongDiagnosis,
    V11FeatureFlags,
    V11MacroIntent,
)
from mix_automation.v11.planner import build_chain_plan
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.intake import resolve_song_intake
from mix_automation.v11_2.perceptual import voice_floor_hz
from mix_automation.v11_2.recipes import builtin_recipe, load_recipe
from mix_automation.v11_2.ride import (
    _monotone_breakpoints,
    apply_ride,
    plan_local_syllable_ride,
    plan_syllable_ride,
    raw_track_trim_db,
    ride_automation_points,
    ride_curve_db,
    soft_limit_db,
    syllable_voicing,
)
from mix_automation.v11_2.space import (
    distance_automation_db,
    distance_slew_db_per_s,
    recorded_decay_db_per_s,
    space_send_corrections,
)
from mix_automation.v11_2.syllables import _importance_fir, level_curve_db, segment_syllables_local
from mix_automation.v11_2.tonal import measure_lowmid_snr, peaking_edges_hz, plan_lowmid_eq
from tests.s1_song_player import SongPlayer, install_fakes, null_db
from tests.test_v11_3_foundation import _render, needs_template
from tests.test_v11_core import _synth_backing, _synth_voice

SR = 44100
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
TEMPO = 120.0


# ------------------------------------------------------------------ synthetic singing
def _sing(levels_db: np.ndarray, *, on_s: float = 0.24, gap_s: float = 0.0, f0: float = 220.0, seed: int = 0) -> np.ndarray:
    """Syllables of ``on_s`` at the given levels, ``gap_s`` apart: noise attack, harmonic vowel, slightly moving pitch."""
    rng = np.random.default_rng(seed)
    period = on_s + gap_s
    x = np.zeros(round((levels_db.size * period + 0.3) * SR))
    burst = signal.butter(2, [3000.0, 9000.0], btype="bandpass", fs=SR, output="sos")
    n = round(on_s * SR)
    tt = np.arange(n) / SR
    env = np.minimum(1.0, tt / 0.008) * np.minimum(1.0, (on_s - tt) / 0.020)
    for i, lv in enumerate(levels_db):
        pitch = f0 * 2.0 ** (rng.integers(-2, 3) / 12.0) * (1.0 + 0.01 * np.sin(2.0 * np.pi * 5.0 * tt))
        ph = 2.0 * np.pi * np.cumsum(pitch) / SR
        y = env * sum(np.sin(h * ph) / h**1.2 for h in range(1, 24) if h * f0 < 9000.0)
        y[: round(0.015 * SR)] += 0.4 * signal.sosfilt(burst, rng.normal(size=round(0.015 * SR)))
        a = round((0.15 + i * period) * SR)
        x[a : a + n] += 0.08 * 10.0 ** (lv / 20.0) * y
    return x


def _nucleus_levels(x: np.ndarray, plan) -> np.ndarray:  # type: ignore[no-untyped-def]
    hop = round(K.LOCAL_ENV_HOP_S * SR)
    level = level_curve_db(signal.oaconvolve(x, _importance_fir(SR), mode="same"), SR, K.STFT_WIN_S, hop)
    at = [(round(s.nucleus_start_s * SR / hop), round(s.nucleus_end_s * SR / hop) + 1) for s in plan.syllables]
    return np.array([10.0 * np.log10(np.mean(10.0 ** (level[a:b] / 10.0))) for a, b in at])


def _spread(v: np.ndarray) -> float:
    return float(np.percentile(v, 90) - np.percentile(v, 10))


def _sung(plan, n: int, from_s: float = 0.0) -> np.ndarray:  # type: ignore[no-untyped-def]
    m = np.zeros(n, dtype=bool)
    for s in plan.syllables:
        m[max(0, round((s.onset_s - from_s) * SR)) : max(0, round((s.end_s - from_s) * SR))] = True
    return m


# ------------------------------------------------------------------ 1. breakpoints
@pytest.mark.parametrize("gap_s", [0.0, 0.003, 0.01, 0.05])
def test_touching_syllables_get_strictly_ordered_breakpoints(gap_s: float) -> None:
    onsets = 0.5 + np.arange(12) * (0.12 + gap_s)
    spans = [(float(t), float(t) + 0.12) for t in onsets]
    gains = [6.9 if i % 2 else -9.0 for i in range(12)]
    t, g = _monotone_breakpoints(spans, gains, [i == 0 for i in range(12)], [i == 11 for i in range(12)])
    assert np.all(np.diff(t) > 0.0)
    # no vertical step: the steepest change is the whole gain range over one ramp
    assert np.max(np.abs(np.diff(g) / np.diff(t))) <= 15.9 / K.OPUS_RAMP_S + 1e-6
    for (a, b), want in zip(spans, gains, strict=True):
        body = np.linspace(a - K.ONSET_PRE_S, b - K.ONSET_PRE_S - K.OPUS_RAMP_S, 50)  # attack and vowel
        assert np.allclose(np.interp(body, t, g), want)
    assert g[0] == 0.0 and g[-1] == 0.0


@pytest.mark.parametrize("gap_s", [0.0, 0.01, 0.06])
def test_every_syllable_receives_its_planned_gain(gap_s: float) -> None:
    levels = np.tile([0.0, -7.0, 1.0, -4.0, 3.0, -9.0], 8)
    x = _sing(levels, gap_s=gap_s)
    plan = plan_local_syllable_ride(x, SR, 1.0, TEMPO)
    assert len(plan.syllables) == levels.size
    assert np.all(np.diff(plan.times_s) > 0.0)
    curve = ride_curve_db(plan, x.size, SR)
    assert np.max(np.abs(np.diff(curve))) < 0.05  # dB per sample
    for s, want in zip(plan.syllables, plan.syllable_gains_db, strict=True):
        inside = curve[round(s.nucleus_start_s * SR) : round(s.nucleus_end_s * SR)]
        assert np.max(np.abs(inside - want)) < 0.05
    before, after = _nucleus_levels(x, plan), _nucleus_levels(apply_ride(x, SR, plan).astype(np.float64), plan)
    # what the ride does to the audio is what it planned, syllable by syllable and in total
    assert np.max(np.abs(after - before - plan.syllable_gains_db)) < 0.3
    assert _spread(after) == pytest.approx(_spread(before + plan.syllable_gains_db), abs=0.3)
    assert _spread(after) < 0.5 * _spread(before)

    if gap_s < K.ONSET_PRE_S:
        # the M5 planner swaps neighbouring gains here, which is what this test is for
        m5 = plan_syllable_ride(x, SR, 1.0)
        got = np.interp([0.5 * (s.nucleus_start_s + s.nucleus_end_s) for s in plan.syllables], m5.times_s, m5.gains_db)
        assert m5.syllable_gains_db.size != len(plan.syllables) or np.max(np.abs(got - m5.syllable_gains_db)) > 1.5


def test_ride_leaves_breaths_and_rests_alone() -> None:
    phrase = _sing(np.array([0.0, -6.0, 0.0, -6.0, 0.0, -6.0]))
    rng = np.random.default_rng(3)
    breath = 0.004 * rng.normal(size=round(0.6 * SR)) * np.hanning(round(0.6 * SR))
    rest = np.zeros(round(1.2 * SR))
    rest[round(0.3 * SR) : round(0.3 * SR) + breath.size] = breath
    x = np.concatenate([phrase, rest, phrase, rest, phrase])
    plan = plan_local_syllable_ride(x, SR, 1.0, TEMPO)
    assert plan.stats["n_phrases"] == 3 and plan.stats["max_lift_db"] > 2.0
    curve = ride_curve_db(plan, x.size, SR)
    for k in range(2):
        a = (k + 1) * phrase.size + k * rest.size
        assert np.max(np.abs(curve[a + round(0.1 * SR) : a + rest.size])) < 1e-9


def test_lifts_are_limited_by_the_fader_and_by_the_noise_floor() -> None:
    g = soft_limit_db(np.array([-30.0, -2.0, 0.0, 2.0, 30.0]), np.array([10.0, 10.0, 7.0, 7.0, 7.0]))
    assert np.allclose(g[1:4], [-2.0, 0.0, 2.0]) and g[0] == pytest.approx(-10.0, abs=0.1) and g[4] == pytest.approx(7.0, abs=0.01)

    levels = np.zeros(40)
    levels[7::10] = -16.0
    x = _sing(levels, gap_s=0.04)
    clean = plan_local_syllable_ride(x, SR, 1.0, TEMPO)
    assert 6.0 < clean.stats["max_lift_db"] <= K.OPUS_MAX_RIDE_LIFT_DB
    # the lane fits the Studio One fader without a static offset in the WAV (M5 needed up to 9 dB)
    assert raw_track_trim_db(ride_automation_points(clean.times_s, clean.gains_db)) == 0.0
    pause = np.zeros(round(0.8 * SR))
    phrases = np.concatenate([x, pause, x, pause, x])
    hiss = np.random.default_rng(0).normal(size=phrases.size)
    lifts = [plan_local_syllable_ride(phrases + a * hiss, SR, 1.0, TEMPO).stats["max_lift_db"] for a in (0.0, 0.002, 0.03)]
    assert lifts[0] == pytest.approx(lifts[1], abs=0.2) and lifts[2] < lifts[0] - 2.0
    assert plan_local_syllable_ride(x, SR, 0.0, TEMPO).times_s.size == 0
    assert plan_local_syllable_ride(np.zeros(SR), SR, 1.0, TEMPO).times_s.size == 0


# ------------------------------------------------------------------ 2. excerpt = whole song
def _drift(x: np.ndarray, window_s: tuple[float, float], tempo: float, planner_fn, *, trim_s: float = 0.0) -> tuple[float, float]:  # type: ignore[no-untyped-def]
    """Share of the sung time in the window where the gains of the whole song and of the excerpt differ by > 1.5 / > 3 dB.

    The excerpt is also 10 dB quieter: the pipeline levels every input by itself. ``trim_s`` leaves out that much at each cut.
    """
    i, j = (round(t * SR) for t in window_s)
    whole, part = planner_fn(x, tempo), planner_fn(10.0 ** (-10.0 / 20.0) * x[i:j], tempo)
    ref = segment_syllables_local(x[i:j], SR)
    m = np.zeros(j - i, dtype=bool)
    for s in ref.syllables:
        m[round(s.onset_s * SR) : round(s.end_s * SR)] = True
    edge = round(trim_s * SR)
    m[:edge] = m[m.size - edge :] = False
    d = np.abs(ride_curve_db(whole, x.size, SR)[i:j] - ride_curve_db(part, j - i, SR))[m]
    return float(np.mean(d > 1.5)), float(np.mean(d > 3.0))


def _local(x: np.ndarray, tempo: float):  # type: ignore[no-untyped-def]
    return plan_local_syllable_ride(x, SR, 1.0, tempo)


def _m5(x: np.ndarray, _tempo: float):  # type: ignore[no-untyped-def]
    return plan_syllable_ride(x, SR, 1.0)


def test_excerpt_and_whole_song_get_the_same_ride() -> None:
    rng = np.random.default_rng(5)

    def section(n_phrases: int, level: float, seed: int) -> np.ndarray:
        parts = []
        for k in range(n_phrases):
            lv = level + rng.normal(0.0, 3.0, size=rng.integers(8, 14))
            parts += [_sing(lv, on_s=0.20, gap_s=0.03, seed=seed + k), np.zeros(round(rng.uniform(0.3, 0.8) * SR))]
        return np.concatenate(parts)

    verse, chorus = section(7, -14.0, 10), section(12, 0.0, 40)
    song = np.concatenate([np.zeros(20 * SR), verse, np.zeros(16 * SR), chorus, np.zeros(16 * SR), section(5, -20.0, 80)])
    song += 1e-5 * rng.normal(size=song.size)
    start = (20 * SR + verse.size + 16 * SR) / SR - 0.4337  # not on any analysis grid
    stop = start + 0.4337 + chorus.size / SR
    assert 34.0 < stop - start < 40.0
    d15, _d3 = _drift(song, (start, stop), TEMPO, _local)
    assert d15 < 0.02
    assert _drift(song, (start, stop), TEMPO, _m5)[0] > 0.05  # the defect this replaces
    # A cut through a phrase takes neighbours away from the syllables within a bar of it, and from no others
    bar_s = 4.0 * 60.0 / TEMPO
    for a in (start + 3.1, start + 7.77):
        assert _drift(song, (a, a + 25.3), TEMPO, _local, trim_s=bar_s)[0] == 0.0


@lru_cache(maxsize=1)
def _raw_lead(name: str) -> np.ndarray:
    return resolve_song_intake(RAW / name, with_harmony=False).lead_mono.astype(np.float64)


@pytest.mark.parametrize(("name", "window_s", "tempo"), [("エバ", (176.0, 212.0), 141.0), ("snow mile", (184.0, 220.0), 143.0)])
def test_judged_excerpts_match_the_whole_take(name: str, window_s: tuple[float, float], tempo: float) -> None:
    if not (RAW / name).is_dir():
        pytest.skip(f"{name} not present")
    x = _raw_lead(name)
    d15, d3 = _drift(x, window_s, tempo, _local)
    print(f"{name}: > 1.5 dB apart {d15:.2%}, > 3 dB apart {d3:.2%} of the sung time")
    assert d15 < 0.02 and d3 < 0.005

    cut = x[round(window_s[0] * SR) : round(window_s[1] * SR)]
    plan = _local(cut, tempo)
    before, after = _nucleus_levels(cut, plan), _nucleus_levels(apply_ride(cut, SR, plan).astype(np.float64), plan)
    assert np.max(np.abs(after - before - plan.syllable_gains_db)) < 0.3
    assert _spread(after) == pytest.approx(_spread(before + plan.syllable_gains_db), abs=0.2)
    assert _spread(after) < 0.75 * _spread(before)


# ------------------------------------------------------------------ 3. low-mids and presence
def _peaking(x: np.ndarray, fc: float, gain_db: float, q: float) -> np.ndarray:
    a, w = 10.0 ** (gain_db / 40.0), 2.0 * np.pi * fc / SR
    al = np.sin(w) / (2.0 * q)
    return signal.lfilter([1.0 + al * a, -2.0 * np.cos(w), 1.0 - al * a], [1.0 + al / a, -2.0 * np.cos(w), 1.0 - al / a], x)


def _peaking_db(f: float, fc: float, gain_db: float, q: float) -> float:
    y = _peaking(np.eye(1, 1 << 14)[0], fc, gain_db, q)
    return float(20.0 * np.log10(np.abs(np.fft.rfft(y))[round(f / SR * (1 << 14))]))


@lru_cache(maxsize=4)
def _voice(f0: float) -> np.ndarray:
    rng = np.random.default_rng(1)
    return _sing(rng.normal(0.0, 2.0, size=90), gap_s=0.03, f0=f0)


def _same_spectrum_noise(x: np.ndarray, seed: int = 2) -> np.ndarray:
    """Backing with exactly the long-term spectrum of ``x`` (random phases)."""
    s = np.fft.rfft(x)
    return np.fft.irfft(np.abs(s) * np.exp(2j * np.pi * np.random.default_rng(seed).random(s.size)), x.size)


def _measure(v: np.ndarray, b: np.ndarray, f0_p10: float) -> LowmidSnrDiagnosis:
    sm = segment_syllables_local(v, SR)
    d = measure_lowmid_snr(v, b, SR, f0_p10, sm, syllable_voicing(v, SR, sm.syllables))
    assert d is not None
    return d


def test_neutral_voice_gets_no_low_mid_or_presence_move() -> None:
    for f0, p10 in ((118.0, 105.0), (220.0, 196.0)):
        v = _voice(f0)
        p = plan_lowmid_eq(_measure(v, _same_spectrum_noise(v), p10))
        assert (p.static_db, p.dynamic_target_db, p.dynamic_range_db, p.presence_db) == (0.0, 0.0, 0.0, 0.0)
        assert p.presence_with(-1.2) == -1.2 and p.presence_with(0.9) == 0.9  # the microphone correction passes through


def test_low_male_boom_is_found_and_cut_above_the_voice_floor() -> None:
    assert voice_floor_hz(np.array([105.0])) == pytest.approx(186.3, abs=0.5)
    v = _voice(118.0)
    boomy = _peaking(v, 320.0, 11.0, 1.4)
    backing = _same_spectrum_noise(v)
    d = _measure(boomy, backing, 105.0)
    assert d.f_floor_hz == pytest.approx(186.3, abs=0.5)
    assert 250.0 < d.x_center_hz < 410.0 and d.x_excess_db > 4.0 and d.x_persistent_db > K.LOWMID_STATIC_MIN_DB
    p = plan_lowmid_eq(d)
    assert p.static_db == pytest.approx(-K.LOWMID_STATIC_SHARE * d.x_persistent_db, abs=1e-6) or p.static_db == -K.LOWMID_STATIC_MAX_DB
    assert 1.2 <= p.dynamic_target_db <= 3.2
    assert peaking_edges_hz(p.center_hz, p.q)[0] >= 0.9 * d.f_floor_hz - 1e-6
    # neither level matters: both cancel out of the comparison
    quiet = _measure(0.1 * boomy, 3.0 * backing, 105.0)
    assert quiet.x_excess_db == pytest.approx(d.x_excess_db, abs=0.05) and quiet.x_center_hz == pytest.approx(d.x_center_hz, rel=0.01)
    assert _measure(v, backing, 105.0).x_excess_db < 1.0


@pytest.mark.parametrize("f0_p10", [75.0, 105.0, 140.0, 196.0, 260.0])
def test_no_low_mid_cut_ever_reaches_below_the_voice_floor(f0_p10: float) -> None:
    floor = voice_floor_hz(np.array([f0_p10]))
    d = LowmidSnrDiagnosis(100, f0_p10, floor, 891.0, 2800.0, 9.0, 8.0, 0.0, 0.0, 2000.0)
    for center in np.geomspace(floor, 891.0, 7):
        for width in (0.33, 0.8, 1.6, 2.4):
            p = plan_lowmid_eq(replace(d, x_center_hz=float(center), x_width_oct=width))
            assert p.static_db < 0.0 and p.dynamic_target_db > 0.0
            assert p.center_hz >= max(K.LOWMID_MIN_CENTER_HZ, 1.15 * floor) - 1e-6
            assert peaking_edges_hz(p.center_hz, p.q)[0] >= 0.9 * floor - 1e-6
            assert _peaking_db(0.9 * floor, p.center_hz, p.static_db, p.q) >= 0.55 * p.static_db


@lru_cache(maxsize=1)
def _diag() -> SongDiagnosis:
    return diagnose_song(_synth_voice(SR, 8.0), _synth_backing(SR, 8.0, style="bright_diffuse_ballad"), SR, song_name="s", tempo_bpm=120.0)


def _with_lowmid(**kw: float) -> SongDiagnosis:
    """A bright close microphone on a dark-sounding low male, like the demon's shot retake."""
    d = _diag()
    lm = LowmidSnrDiagnosis(120, 105.0, 186.3, 890.9, 2794.0, 8.0, 7.5, 422.0, 1.12, 2288.0)
    voc = replace(
        d.vocal, f0_p10_hz=105.0, ltass_dev_db={**d.vocal.ltass_dev_db, "chest_prox": 10.9, "box_lowmid": 6.6, "presence": 4.8},
        fixed_resonance_peaks_hz=((180.0, 4.0), (1200.0, 4.0)),
    )
    return replace(d, vocal=voc, tonal_target_delta_db={**d.tonal_target_delta_db, "presence": -2.3}, lowmid_snr=replace(lm, **kw))


def test_planner_replaces_the_fixed_low_mid_rules() -> None:
    d = _with_lowmid()
    base = replace(V11FeatureFlags.v11_2_m5(), lowmid_snr_excess_eq=False)
    old = {s.slot_id: s for s in build_chain_plan(d, V11MacroIntent(), feature_flags=base).lead_stages}
    new = {s.slot_id: s for s in build_chain_plan(d, V11MacroIntent(), feature_flags=replace(base, lowmid_snr_excess_eq=True)).lead_stages}
    assert {185.0, 440.0, 180.0} <= {c["freq_hz"] for c in old["pre_eq"].params["bands"]}
    cuts = new["pre_eq"].params["bands"]
    assert [c["freq_hz"] for c in cuts] == [422.0, 1200.0]  # the notch at 180 Hz would thin the fundamentals
    assert cuts[0]["gain_db"] == pytest.approx(-0.35 * 7.5, abs=0.01)
    post = new["post_eq"]
    assert post.plugin_key == "persistent_q" and "fallback_lowmid_static" not in post.params
    dyn = post.params["dynamic_bands"]
    assert [b["kind"] for b in dyn] == ["lowmid_boom"] and dyn[0]["freq_hz"] == 422.0
    assert dyn[0]["target_top20_atten_db"] == pytest.approx(3.2) and dyn[0]["max_bottom50_atten_db"] <= 0.5
    assert dyn[0]["voice_body_hz"] == [94.5, 186.3]
    static = {b["band"]: b for b in post.params["bands"]}
    assert not {"chest_prox", "box_lowmid"} & set(static)
    # buried core: the average-spectrum rule wanted to cut presence further, the backing says lift it
    assert static["presence"]["gain_db"] == pytest.approx(1.8) and static["presence"]["freq_hz"] == 2288.0
    assert _peaking_db(6500.0, 2288.0, 1.8, 0.85) < K.JND_LEVEL_DB  # sibilants stay as they are

    even = replace(base, lowmid_snr_excess_eq=True)
    stages = build_chain_plan(_with_lowmid(x_excess_db=0.3, x_persistent_db=0.0), V11MacroIntent(), feature_flags=even).lead_stages
    slots = {s.slot_id: s for s in stages}
    assert [c["freq_hz"] for c in slots["pre_eq"].params["bands"]] == [1200.0]
    assert "dynamic_bands" not in slots["post_eq"].params
    # a diagnosis without the measurement keeps the older rules
    fallback = build_chain_plan(replace(d, lowmid_snr=None), V11MacroIntent(), feature_flags=even).lead_stages
    assert [s.params for s in fallback] == [s.params for s in old.values()]


def test_presence_lift_fades_in_with_the_excess() -> None:
    d = _with_lowmid().lowmid_snr
    assert d is not None
    lifts = [plan_lowmid_eq(replace(d, x_excess_db=x)).presence_db for x in (2.9, 3.1, 5.0, 8.0, 20.0)]
    assert lifts[0] == 0.0 and lifts == sorted(lifts) and lifts[1] == pytest.approx(0.63) and lifts[-1] == 1.8
    # a wanted microphone cut gives way gradually, not at one threshold
    kept = [plan_lowmid_eq(replace(d, x_excess_db=x)).presence_with(-2.0) for x in (3.1, 5.0, 7.0)]
    assert kept[0] < -1.2 < kept[1] < kept[2] == pytest.approx(1.8)


class _DynamicEq:
    """Stand-in for Persistent Q with one downward dynamic peak (level of its own band against the threshold)."""

    def __init__(self, leak_hz: float = 0.0) -> None:
        self.__dict__.update(values={}, parameters={}, leak_hz=leak_hz)

    def __setattr__(self, name: str, value: object) -> None:
        self.values[name] = value

    def __call__(self, audio: np.ndarray, sr: int, reset: bool = True) -> np.ndarray:
        x = np.atleast_2d(np.asarray(audio, dtype=np.float64))[0]
        y = x.copy()
        for i in range(1, 17):
            if self.values.get(f"band_{i}_dynamic"):
                fc, q = float(self.values[f"band_{i}_frequency"]), float(self.values[f"band_{i}_q"])
                b, a = signal.iirpeak(fc, q, fs=sr)
                side = signal.lfilter(b, a, x)
                lo, hi = signal.butter(1, 15.0, fs=sr)
                over = 10.0 * np.log10(np.maximum(signal.lfilter(lo, hi, side**2), 1e-14)) - float(self.values[f"band_{i}_threshold"])
                cut = np.clip(over * (1.0 - 1.0 / float(self.values[f"band_{i}_ratio"])), 0.0, float(self.values[f"band_{i}_dynamic_range"]))
                g = 10.0 ** (-cut / 20.0) - 1.0
                y += g * side
                if self.leak_hz:  # a faulty band that also pulls the fundamentals down
                    bl, al = signal.iirpeak(self.leak_hz, 1.0, fs=sr)
                    y += g * signal.lfilter(bl, al, x)
        return np.tile(y, (np.atleast_2d(audio).shape[0], 1)).astype(np.float32)


def test_dynamic_band_is_guarded_by_the_singers_own_fundamentals(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(dsp_core, "set_vst3_param_strict", lambda plug, name, value: setattr(plug, name, value))
    v = _voice(118.0)
    k = np.arange(v.size) // round(1.1 * SR) % 3 == 0
    x = np.where(k, _peaking(v, 320.0, 10.0, 1.4), v).astype(np.float32)  # boomy now and then
    spec = {
        "kind": "lowmid_boom", "freq_hz": 320.0, "q": 1.4, "ratio": 4.5, "knee_db": 1.5, "attack_ms": 12.0, "release_ms": 110.0,
        "max_range_db": 4.0, "target_top20_atten_db": 2.0, "max_bottom50_atten_db": 0.5, "voice_body_hz": [94.5, 186.3],
    }  # fmt: skip
    _y, (log,) = dsp_core._calibrate_post_eq_dynamic_bands(_DynamicEq(), x, v.astype(np.float32), SR, [], [spec])
    assert log["applied"] and log["guard_range_steps"] == 0 and set(log["vowel_p25_rel_static_db"]) == {"voice_body"}
    assert 1.0 < log["top20_atten_db"] < 3.0 and log["bottom50_atten_db"] <= 0.5
    _y, (log,) = dsp_core._calibrate_post_eq_dynamic_bands(_DynamicEq(leak_hz=120.0), x, v.astype(np.float32), SR, [], [spec])
    assert log["guard_range_steps"] > 0 or not log["applied"]


# ------------------------------------------------------------------ 4. space
def test_send_levels_follow_tail_brightness_recorded_room_and_depth() -> None:
    def fix(**kw: float):  # type: ignore[no-untyped-def]
        args = {"plate_lpf_hz": 4400.0, "decay_db_per_s": 0.0, "depth_offset_db": 0.0, "packing_density": 0.95}
        return space_send_corrections(**{**args, **kw})

    assert (fix().room_db, fix().plate_db, fix().delay_db) == (0.0, 0.0, 0.0)
    warm, bright = fix(plate_lpf_hz=3000.0), fix(plate_lpf_hz=6500.0)
    assert 0.4 < warm.plate_db < 0.7 and warm.delay_db == warm.plate_db and warm.room_db == 0.0
    assert -0.8 < bright.plate_db < -0.5
    assert fix(decay_db_per_s=400.0).plate_db == 0.0  # dry booth
    roomy = [fix(decay_db_per_s=60.0 / rt60).plate_db for rt60 in (0.4, 0.6, 1.5)]
    assert 0.0 > roomy[0] > roomy[1] > roomy[2] == -2.0
    assert fix(decay_db_per_s=60.0).room_db == -2.0 and fix(decay_db_per_s=60.0).delay_db == 0.0
    tucked, moderate = fix(depth_offset_db=-1.5), fix(packing_density=0.55)
    assert tucked.room_db == moderate.room_db == pytest.approx(0.8) and tucked.plate_db == 0.0
    assert fix(depth_offset_db=1.0).room_db == 0.0


def test_planner_applies_the_send_corrections_only_with_the_switch() -> None:
    d = _diag()
    flags = V11FeatureFlags.v11_2_m5()

    def sends(lpf80: float, on: bool) -> tuple[float, float]:
        dd = replace(d, backing=replace(d.backing, diffuse_lpf_80pct_hz=lpf80, space_confidence=0.95, packing_density=0.95))
        sp = build_chain_plan(dd, V11MacroIntent(), feature_flags=replace(flags, space_diffuse_match_v2=on)).space
        return sp.plate_send_db, sp.plate_lpf_hz

    (warm0, f_warm), (bright0, f_bright) = sends(2600.0, False), sends(8000.0, False)
    assert f_warm < 3300.0 and f_bright > 7000.0
    assert sends(2600.0, True)[0] - warm0 == pytest.approx(-1.15 * np.log2(f_warm / 4400.0), abs=0.011)
    assert sends(8000.0, True)[0] - bright0 == pytest.approx(-1.15 * np.log2(f_bright / 4400.0), abs=0.011)


def test_recorded_room_is_read_from_the_syllable_releases() -> None:
    one = _sing(np.array([0.0, -2.0, 0.0]))
    dry = np.concatenate([np.concatenate([one, np.zeros(round(0.9 * SR))]) for _ in range(12)])

    def rate(x: np.ndarray) -> float:
        sm = segment_syllables_local(x, SR)
        return recorded_decay_db_per_s(sm, syllable_voicing(x, SR, sm.syllables))

    def in_room(rt60: float) -> np.ndarray:
        n = round(1.2 * rt60 * SR)
        ir = np.random.default_rng(4).normal(size=n) * 10.0 ** (-3.0 * np.arange(n) / (rt60 * SR))
        wet = signal.oaconvolve(dry, ir)[: dry.size]
        return dry + wet * 10.0 ** (-8.0 / 20.0) * np.sqrt(np.mean(dry**2) / np.mean(wet**2))

    assert rate(dry) > 60.0 / 0.3  # nothing deducted
    assert rate(in_room(0.6)) == pytest.approx(60.0 / 0.6, rel=0.35)
    assert rate(in_room(1.0)) < rate(in_room(0.6)) < rate(in_room(0.35))
    assert rate(np.zeros(SR)) == 0.0


def _arrangement(voice_db: tuple[float, ...], backing_db: tuple[float, ...], section_s: float = 12.0) -> tuple[np.ndarray, np.ndarray]:
    n = round(section_s * SR)
    one = _sing(np.zeros(round(section_s / 0.27)), gap_s=0.03)[:n]
    v = np.concatenate([np.pad(one, (0, n - one.size)) * 10.0 ** (g / 20.0) for g in voice_db])
    noise = np.random.default_rng(9).normal(size=v.size)
    b = signal.sosfilt(signal.butter(1, [80.0, 6000.0], btype="bandpass", fs=SR, output="sos"), noise)
    return v, 0.02 * b * np.repeat(10.0 ** (np.asarray(backing_db) / 20.0), n)


def _lane(v: np.ndarray, b: np.ndarray, tempo: float = 141.0, follow: float = 0.55) -> np.ndarray:
    return distance_automation_db(
        v, b, SR, tempo_bpm=tempo, follow=follow, max_abs_db=3.0, max_slew_db_per_s=distance_slew_db_per_s(tempo)
    ).values_db


def test_quiet_bridge_follows_the_arrangement_down() -> None:
    # chorus, chorus, bridge (the backing drops 16 dB, the voice 8), chorus: the voice would stand out in the bridge
    v, b = _arrangement((0.0, 0.0, -8.0, 0.0), (0.0, 0.0, -16.0, 0.0))
    lane = _lane(v, b)
    s = round(12.0 / K.DISTANCE_HOP_S)
    chorus, bridge = lane[s + 60 : 2 * s - 60], lane[2 * s + 80 : 3 * s - 80]
    assert abs(np.mean(chorus)) < 0.3 and -3.0 < np.mean(bridge) < -1.5
    assert np.max(np.abs(lane)) < 3.0  # bends into the limit
    assert np.max(np.abs(np.diff(lane))) <= 141.0 / 60.0 * K.DISTANCE_HOP_S + 1e-9  # one dB per beat

    # the voice almost disappears in the bridge: no lift there, but a lift where the full band buries it
    v, b = _arrangement((0.0, 0.0, -30.0, 0.0), (0.0, 0.0, -16.0, 0.0))
    assert np.max(_lane(v, b)[2 * s + 80 : 3 * s - 80]) < 0.1
    v, b = _arrangement((0.0, 0.0, -10.0, 0.0), (0.0, 0.0, 0.0, 0.0))
    buried = _lane(v, b)[2 * s + 80 : 3 * s - 80]
    assert 2.0 < np.mean(buried) < 3.0


def test_distance_lane_ignores_bass_and_holds_through_pauses() -> None:
    v, b = _arrangement((0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
    t = np.arange(v.size) / SR
    bass = np.where((t > 12.0) & (t < 24.0), 0.3 * np.sin(2.0 * np.pi * 55.0 * t), 0.0)
    assert np.max(np.abs(_lane(v, b + bass) - _lane(v, b))) < 0.1
    # a phrase after a long pause starts at its level: the lane does not come back to 0 dB in between
    v, b = _arrangement((0.0, 0.0, -8.0), (0.0, 0.0, -16.0))
    s = round(12.0 * SR)
    v[2 * s + round(4.0 * SR) : 2 * s + round(8.0 * SR)] = 0.0
    bridge = _lane(v, b)[round(26.5 / K.DISTANCE_HOP_S) : round(34.0 / K.DISTANCE_HOP_S)]
    assert np.max(bridge) < -1.2
    assert not np.any(_lane(np.zeros(SR), b[:SR])) and not np.any(_lane(v, np.zeros_like(v)))


# ------------------------------------------------------------------ 5. the recipe
def test_opus_recipe_is_complete_and_carbon_waits_for_stage_3() -> None:
    assert load_recipe("opus_v11_3").feature_flags.pending == ()
    assert load_recipe("carbon_v11_3").feature_flags.pending == ("carbon_backing_ride", "light_serial_comp", "harmony_bus_polish")
    assert set(load_recipe("carbon_v11_3").feature_flags.pending) == V11_3_PENDING_FLAGS


@needs_template
def test_opus_song_file_plays_the_python_mix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    want = load_recipe("opus_v11_3")
    m5 = V11FeatureFlags.v11_2_m5().to_dict()
    extra = {k: v for k, v in want.feature_flags.to_dict().items() if v != m5[k]}
    res, out = _render(tmp_path, monkeypatch, **extra)
    assert res.plan.feature_flags == want.feature_flags and res.plan.ride_strength == want.ride_strength
    stages = {e.get("stage"): e for e in res.stage_log}
    assert "switches_without_effect" not in stages
    assert stages["syllable_ride"]["planner"] == "opus_local_ride" and stages["syllable_ride"]["n_syllables"] > 10
    assert stages["distance_automation_v2"]["largest_share_of_limit"] < 1.0
    assert any(line.startswith("[Low-mid SNR]") for line in res.plan.summary_lines)
    assert out["ride"]["raw_track"]["trim_db"] == 0.0

    s1 = SongPlayer(Path(res.song_path))
    assert all(null_db(out["lead_chain_input"], side) < -100.0 for side in s1.bus_input("Vocal Lead"))
    assert null_db(out["vocal_bus"], s1.output("Vocal Bus")) <= -65.0
    assert null_db(out["master"], s1.output("メイン")) <= -65.0


@pytest.mark.parametrize("name", ["v11_0", "v11_1", "v11_2_base", "v11_2_m5"])
def test_older_presets_never_reach_the_new_processing(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """The sound of these presets was compared bit by bit with commit 7ac48dd (2026-12-25); this keeps it that way."""

    def forbidden(*_a, **_k):  # type: ignore[no-untyped-def]
        raise AssertionError(f"{name} must not use v11.3 processing")

    install_fakes(monkeypatch)
    monkeypatch.setattr(dsp_core, "plan_local_syllable_ride", forbidden)
    monkeypatch.setattr(dsp_core, "distance_automation_db", forbidden)
    for fn in ("plan_lowmid_eq", "space_send_corrections", "distance_slew_db_per_s"):
        monkeypatch.setattr(planner, fn, forbidden)
    recipe = builtin_recipe(name)
    v, b = _synth_voice(SR, 8.0), _synth_backing(SR, 8.0, style="dense_rock_wall")
    outs = []
    for d in (_with_lowmid(), replace(_with_lowmid(), lowmid_snr=None, recorded_decay_db_per_s=0.0)):
        plan = build_chain_plan(d, V11MacroIntent(), feature_flags=recipe.feature_flags, ride_strength=recipe.ride_strength)
        assert plan.max_slew_db_per_s == 1.2
        for st in plan.lead_stages:
            assert not any("voice_body_hz" in band for band in st.params.get("dynamic_bands", []))
        outs.append((plan, dsp_core.execute_v11_chain(v, b, SR, d, plan, cue_weights=DistanceCueWeights())))
    # the new measurements in the diagnosis change nothing either
    assert outs[0][0] == outs[1][0]
    assert np.array_equal(outs[0][1]["master"], outs[1][1]["master"])
