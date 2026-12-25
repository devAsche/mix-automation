"""v11.3 stage 3 (Track C): ride against the backing, lighter serial compression, FX Mid Body band, harmony bus inserts.

No plugin is loaded: synthetic signals, the stand-ins of ``s1_song_player`` and read-only checks on the local raw takes.
"""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import signal

from mix_automation.v8 import s1_preset as sp
from mix_automation.v11 import dsp_core, planner
from mix_automation.v11.models import DistanceCueWeights, V11FeatureFlags, V11MacroIntent
from mix_automation.v11.planner import build_chain_plan
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.harmony import HarmonyLane
from mix_automation.v11_2.intake import resolve_song_intake
from mix_automation.v11_2.parallel import parallel_mid_spec, singer_mid_band_hz
from mix_automation.v11_2.perceptual import audibility_loss_fn
from mix_automation.v11_2.recipes import builtin_recipe, load_recipe
from mix_automation.v11_2.ride import (
    RidePlan,
    _slew_limited,
    plan_backing_aware_ride,
    plan_local_syllable_ride,
    ride_automation_points,
    ride_curve_db,
    syllable_voicing,
)
from mix_automation.v11_2.syllables import segment_syllables_local
from tests.s1_song_player import SongPlayer, install_fakes, null_db
from tests.test_v11_3_foundation import DUR_S, _inst, _phrase, _render, _write, needs_template
from tests.test_v11_3_opus import _sing, _with_lowmid
from tests.test_v11_core import _synth_backing, _synth_voice

SR = 44100
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
TEMPO = 120.0
OLD_PRESETS = ("v11_0", "v11_1", "v11_2_base", "v11_2_m5")


# ------------------------------------------------------------------ 1. ride against the backing
def _band_noise(n: int, lo: float, hi: float, seed: int) -> np.ndarray:
    sos = signal.butter(2, [lo, hi], btype="bandpass", fs=SR, output="sos")
    y = signal.sosfilt(sos, np.random.default_rng(seed).normal(size=n))
    return y / np.sqrt(np.mean(y**2))


def _backing(n: int, level: float = 0.02, seed: int = 11) -> np.ndarray:
    b = _band_noise(n, 80.0, 6000.0, seed) * level
    return np.stack([b, b])


def _murmur(dur_s: float, level: float, seed: int = 4) -> np.ndarray:
    """A whispered vowel: noise with a body and formants, no pitch, hardly any hiss."""
    n = round(dur_s * SR)
    env = np.minimum(1.0, np.arange(n) / (0.02 * SR)) * np.minimum(1.0, np.arange(n)[::-1] / (0.03 * SR))
    return level * env * (_band_noise(n, 250.0, 900.0, seed) + 0.5 * _band_noise(n, 900.0, 2200.0, seed + 1))


def _breath(dur_s: float, level: float, seed: int = 3) -> np.ndarray:
    n = round(dur_s * SR)
    return level * np.hanning(n) * _band_noise(n, 1500.0, 9500.0, seed)


def _mean_gain(plan: RidePlan, n: int, a_s: float, b_s: float) -> float:
    return float(np.mean(ride_curve_db(plan, n, SR)[round(a_s * SR) : round(b_s * SR)]))


def test_murmured_word_is_lifted_and_breaths_between_phrases_are_not() -> None:
    line = _sing(np.zeros(8), gap_s=0.03)
    at = round((0.15 + 4 * 0.27) * SR)  # the fifth word is whispered and quiet
    line[at - round(0.01 * SR) : at + round(0.25 * SR)] = 0.0
    word = _murmur(0.24, 0.010)
    line[at : at + word.size] = word
    rest = np.zeros(round(1.2 * SR))
    breath = _breath(0.5, 0.012)
    rest[round(0.35 * SR) : round(0.35 * SR) + breath.size] = breath
    x = np.concatenate([line, rest, line, rest, line])
    b = _backing(x.size)

    sm = segment_syllables_local(x, SR)
    voicing = syllable_voicing(x, SR, sm.syllables)
    centre = (at + 0.12 * SR) / SR
    murmured = [v for s, v in zip(sm.syllables, voicing, strict=True) if s.onset_s < centre < s.end_s]
    assert murmured == [0.0]  # what the pitch test of the older rides cannot see

    plan = plan_backing_aware_ride(x, b, SR, 1.0, TEMPO)
    assert plan.stats["planner"] == "carbon_backing_ride" and plan.stats["n_phrases"] == 3
    lifted = _mean_gain(plan, x.size, centre - 0.06, centre + 0.06)
    assert lifted > 4.0
    assert _mean_gain(plan_local_syllable_ride(x, SR, 1.0, TEMPO), x.size, centre - 0.06, centre + 0.06) <= 0.0
    assert lifted > _mean_gain(plan, x.size, centre + 0.40, centre + 0.52) + 4.0  # the loud words next to it are not
    curve = ride_curve_db(plan, x.size, SR)
    for k in range(2):
        a = (k + 1) * line.size + k * rest.size
        assert not np.any(curve[a + round(0.05 * SR) : a + rest.size])  # exactly 0 dB, breath included


def test_breath_inside_a_phrase_is_not_lifted() -> None:
    line = _sing(np.zeros(6), gap_s=0.03)
    gap = np.zeros(round(0.02 * SR))
    breath = _breath(0.30, 0.012)
    x = np.concatenate([line[: -round(0.3 * SR)], gap, breath, gap, line[round(0.14 * SR) :]] * 2)
    plan = plan_backing_aware_ride(x, _backing(x.size), SR, 1.0, 60.0)  # half a beat = 0.5 s: no phrase break here
    at = (line.size - round(0.3 * SR) + gap.size + breath.size / 2) / SR
    assert abs(_mean_gain(plan, x.size, at - 0.05, at + 0.05)) < 0.5


def test_word_under_a_backing_surge_is_lifted_more() -> None:
    levels = np.zeros(24)
    levels[[7, 17]] = -5.0  # two equally quiet words
    x = _sing(levels, gap_s=0.03)
    b = _backing(x.size)
    a = 0.15 + 17 * 0.27
    i = np.arange(round((a - 0.05) * SR), round((a + 0.29) * SR))
    b[:, i] += 2.5 * 0.02 * _band_noise(i.size, 1000.0, 4000.0, 21) * np.hanning(i.size)
    plan = plan_backing_aware_ride(x, b, SR, 1.0, TEMPO)
    plain = _mean_gain(plan, x.size, 0.15 + 7 * 0.27 + 0.05, 0.15 + 7 * 0.27 + 0.19)
    masked = _mean_gain(plan, x.size, a + 0.05, a + 0.19)
    assert plain > 2.0 and masked > plain + 1.5
    # the ride without a backing treats both the same
    local = plan_local_syllable_ride(x, SR, 1.0, TEMPO)
    assert abs(_mean_gain(local, x.size, a + 0.05, a + 0.19) - _mean_gain(local, x.size, 2.09, 2.23)) < 0.5


def test_decaying_vowel_tail_is_supported_inside_the_syllable() -> None:
    parts = []
    for k in range(5):
        long = _sing(np.zeros(1), on_s=0.9, seed=k)
        t = np.maximum(np.arange(long.size) / SR - 0.15 - 0.30, 0.0)
        parts += [_sing(np.zeros(4), gap_s=0.03, seed=k)[: -round(0.3 * SR)], long * 10.0 ** (-25.0 * t / 20.0)]
    x = np.concatenate(parts)
    plan = plan_backing_aware_ride(x, _backing(x.size), SR, 1.0, TEMPO)
    period = (parts[0].size + parts[1].size) / SR
    start = parts[0].size / SR + 0.15
    early = np.mean([_mean_gain(plan, x.size, k * period + start + 0.10, k * period + start + 0.25) for k in range(5)])
    tail = np.mean([_mean_gain(plan, x.size, k * period + start + 0.60, k * period + start + 0.75) for k in range(5)])
    assert tail > early + 4.0
    assert plan.stats["quiet_frames_rescued_share"] > 0.4


def test_ride_curve_is_smooth_and_keeps_attack_and_vowel_together() -> None:
    target = np.array([0.0, 0.0, 9.0, 9.0, -5.0, 9.0, 9.0, 0.0, 0.0])
    weight = (target != 0.0).astype(float)
    g = _slew_limited(target, 1.0, weight)
    assert np.max(np.abs(np.diff(g))) <= 1.0 + 1e-9 and not np.any(g[weight == 0.0])
    assert np.allclose(_slew_limited(np.zeros(5), 1.0, np.ones(5)), 0.0)

    rng = np.random.default_rng(8)
    x = _sing(rng.normal(0.0, 4.0, size=60), on_s=0.26, gap_s=0.02)
    plan = plan_backing_aware_ride(x, _backing(x.size), SR, 1.0, TEMPO)
    slope = np.abs(np.diff(plan.gains_db) / np.diff(plan.times_s))
    assert np.all(np.diff(plan.times_s) > 0.0) and np.max(slope) <= K.CARBON_RIDE_SLEW_DB_PER_S + 1e-6
    curve = ride_curve_db(plan, x.size, SR)
    d = [
        np.mean(curve[round(s.onset_s * SR) : round(s.attack_end_s * SR)]) - np.mean(curve[round(s.nucleus_start_s * SR) : round(s.nucleus_end_s * SR)])
        for s in plan.syllables
    ]
    assert abs(np.median(d)) < 1.0
    # and the Studio One lane is that curve
    pt, pg = np.asarray(ride_automation_points(plan.times_s, plan.gains_db)).T
    ts = np.arange(x.size) / SR
    assert np.max(np.abs(np.interp(ts, pt, pg) - curve)) < 0.1


def test_ride_limits_and_missing_signals() -> None:
    levels = np.zeros(40)
    levels[7::10] = -18.0
    x = _sing(levels, gap_s=0.04)
    pause = np.zeros(round(0.8 * SR))
    x = np.concatenate([x, pause, x, pause, x])
    b = _backing(x.size)
    clean = plan_backing_aware_ride(x, b, SR, 1.0, TEMPO)
    assert 5.0 < clean.stats["max_lift_db"] <= K.CARBON_MAX_RIDE_LIFT_DB
    assert clean.stats["max_cut_db"] <= K.CARBON_MAX_RIDE_CUT_DB
    hiss = np.random.default_rng(0).normal(size=x.size)
    noisy = plan_backing_aware_ride(x + 0.02 * hiss, b, SR, 1.0, TEMPO)
    assert noisy.stats["max_lift_db"] < clean.stats["max_lift_db"] - 1.5  # a lift never uncovers the noise of the take
    # a backing that stops does not turn the voice down with it
    stops = b.copy()
    stops[:, : x.size // 2] = 0.0
    for backing in (stops, np.zeros_like(b), b[:, : x.size // 3]):
        g = plan_backing_aware_ride(x, backing, SR, 1.0, TEMPO)
        assert np.all(np.isfinite(g.gains_db)) and np.percentile(g.gains_db, 25) > -3.0
    assert plan_backing_aware_ride(x, b, SR, 0.0, TEMPO).times_s.size == 0
    assert plan_backing_aware_ride(np.zeros(SR), b[:, :SR], SR, 1.0, TEMPO).times_s.size == 0


def _drift(x: np.ndarray, b: np.ndarray, window_s: tuple[float, float], tempo: float) -> float:
    """Share of the sung time where whole song and excerpt differ by > 1.5 dB; both are gain-staged as the engine does."""

    def ride(v: np.ndarray, inst: np.ndarray) -> np.ndarray:
        staged, _g = dsp_core._level_mono_to_work(v.astype(np.float32), SR)
        work = inst * 10.0 ** ((dsp_core.INST_WORK_LUFS - dsp_core._measure_active_lufs_stereo(inst, SR)) / 20.0)
        return ride_curve_db(plan_backing_aware_ride(staged, work, SR, 1.0, tempo), v.size, SR)

    i, j = (round(t * SR) for t in window_s)
    sung = np.zeros(j - i, dtype=bool)
    for s in segment_syllables_local(x[i:j], SR).syllables:
        sung[round(s.onset_s * SR) : round(s.end_s * SR)] = True
    return float(np.mean(np.abs(ride(x, b)[i:j] - ride(x[i:j], b[:, i:j]))[sung] > 1.5))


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
    backing = _backing(song.size)
    backing[:, : 20 * SR + verse.size + 8 * SR] *= 0.3
    start = (20 * SR + verse.size + 16 * SR) / SR - 0.4337  # not on any analysis grid
    assert _drift(song, backing, (start, start + 0.4337 + chorus.size / SR), TEMPO) < 0.02


@pytest.mark.parametrize(("name", "window_s", "tempo"), [("エバ", (176.0, 212.0), 141.0), ("snow mile", (184.0, 220.0), 143.0)])
def test_judged_excerpts_match_the_whole_take(name: str, window_s: tuple[float, float], tempo: float) -> None:
    if not (RAW / name).is_dir():
        pytest.skip(f"{name} not present")
    song = resolve_song_intake(RAW / name, with_harmony=False)
    d = _drift(song.lead_mono, song.inst_stereo, window_s, tempo)
    print(f"{name}: > 1.5 dB apart {d:.2%} of the sung time")
    assert d < 0.02


# ------------------------------------------------------------------ 2. compression and FX Mid Body
def _plans(density: float, crest: float, swing: float, **kw):  # type: ignore[no-untyped-def]
    d = _with_lowmid(**kw.pop("lowmid", {}))
    d = replace(
        d,
        vocal=replace(d.vocal, crest_db=crest, micro_dyn_p90_p10_db=9.0, macro_swing_p95_p15_db=swing),
        backing=replace(d.backing, packing_density=density, **kw),
    )
    return [
        build_chain_plan(d, V11MacroIntent(), feature_flags=load_recipe(n).feature_flags, ride_strength=1.0)
        for n in ("opus_v11_3", "carbon_v11_3")
    ]


def _comp(plan) -> dict[str, dict]:  # type: ignore[no-untyped-def]
    return {s.role: {"key": s.plugin_key, **s.params} for s in (*plan.lead_stages, *plan.bus_stages) if "comp" in s.slot_id or s.slot_id == "bus_glue"}


def _planned_gr(plan) -> float:  # type: ignore[no-untyped-def]
    c = _comp(plan)
    return c.get("peak_catcher", {}).get("target_gr_db", 0.0) + c["output_dyn_leveler"]["max_gr_db"] + c.get("bus_glue_comp", {}).get("target_gr_db", 0.0)


def test_carbon_compresses_less_than_opus() -> None:
    bright = {"backing_archetype": "bright_pop_electronic", "spectral_tilt_db_per_oct": -4.0}
    wall = {"backing_archetype": "dense_rock_wall", "spectral_tilt_db_per_oct": -4.0}
    ballad = {"backing_archetype": "warm_band", "spectral_tilt_db_per_oct": -5.6}
    for density, crest, swing, look in ((0.8, 15.0, 14.0, wall), (0.5, 13.0, 9.0, bright), (0.5, 13.0, 9.0, ballad), (0.2, 11.0, 6.0, ballad)):
        opus, carbon = _plans(density, crest, swing, **look)
        assert _planned_gr(carbon) <= 0.65 * _planned_gr(opus)
        assert 4.6 <= carbon.target_output_micro_dyn_db <= 8.5
        assert carbon.target_output_micro_dyn_db > opus.target_output_micro_dyn_db
        assert carbon.comp_stage_count <= opus.comp_stage_count
        c = _comp(carbon)
        assert c["output_dyn_leveler"]["key"] == ("uad_la2a" if look is ballad else "waves_rcomp" if look is bright else "waves_c1")
        assert c["output_dyn_leveler"]["max_gr_db"] == {1: 3.2, 2: 3.8, 3: 4.2}[carbon.comp_stage_count]
        if carbon.comp_stage_count > 1:
            peak = c["peak_catcher"]
            assert 1.2 <= peak["target_gr_db"] <= 2.8 and peak["attack_ms"] <= 2.0
            assert peak["ratio"] == {2: 2.5, 3: 3.0}[carbon.comp_stage_count]
            assert peak["key"] != "waves_cla76"  # its lowest ratio is 4:1
        if carbon.comp_stage_count == 3:
            assert c["bus_glue_comp"]["target_gr_db"] <= 1.0


def test_third_stage_needs_a_dense_song_and_a_wide_swing() -> None:
    opus, carbon = _plans(0.5, 24.0, 16.0, backing_archetype="dense_rock_wall")
    assert opus.comp_stage_count == 3 and carbon.comp_stage_count == 2 and not carbon.bus_stages
    assert _plans(0.8, 15.0, 14.0, backing_archetype="dense_rock_wall")[1].comp_stage_count == 3


def test_mid_body_band_follows_the_singer() -> None:
    opus, carbon = _plans(0.6, 13.0, 9.0)
    lm = _with_lowmid().lowmid_snr
    assert lm is not None and opus.parallel_mid_band_hz is None
    spec = parallel_mid_spec(carbon)
    assert spec is not None and spec.channel == "FX Mid Body" and spec.band_hz == carbon.parallel_mid_band_hz
    assert spec.band_hz == pytest.approx((1.10 * 422.0, 2600.0), abs=0.1)  # above the boom, at the lower bound of the top edge
    assert spec.band_hz[0] > lm.f_floor_hz and spec.band_hz[1] < lm.f_sib_lo_hz
    clean = replace(lm, x_excess_db=1.0, f_sib_lo_hz=4500.0)
    assert singer_mid_band_hz(clean) == pytest.approx((1.25 * 186.3, 0.82 * 4500.0), abs=0.1)
    assert singer_mid_band_hz(replace(clean, f_floor_hz=600.0, f_sib_lo_hz=9000.0)) == (520.0, 4200.0)
    # a recipe override wins, and without the measurement the default band stays
    over = replace(carbon, extra_params={"parallel_mid": {"lo_hz": 300.0}})
    assert parallel_mid_spec(over).band_hz == (300.0, spec.band_hz[1])
    assert parallel_mid_spec(replace(carbon, parallel_mid_band_hz=None)).band_hz == K.PARALLEL_MID_BAND_HZ


# ------------------------------------------------------------------ 3. harmony buses
def _lanes() -> list[HarmonyLane]:
    return [
        HarmonyLane("harm+5", Path("a.wav"), "upper_harm", _phrase(7, 1.0, 7.0, f0=330.0)),
        HarmonyLane("harm suboc", Path("b.wav"), "sub_octave", _phrase(8, 1.0, 7.0, f0=110.0)),
    ]


def _harmony(monkeypatch: pytest.MonkeyPatch, pocket_hz: float | None, offset_db: float = 0.0):  # type: ignore[no-untyped-def]
    install_fakes(monkeypatch)
    n = round(DUR_S * SR)
    lead = _synth_voice(SR, DUR_S)[:n]
    refs = (np.stack([lead, lead]), _synth_backing(SR, DUR_S)[:, :n], lead)
    out = dsp_core._render_harmony(
        dsp_core.PluginPool(), _lanes(), SR, n, 1.0, -20.0, staged=True, level_offset_db=offset_db, collector=None,
        level_budget=True, masking_refs=refs, polish_pocket_hz=pocket_hz,
    )  # fmt: skip
    return refs, out


def test_harmony_buses_are_compressed_and_still_meet_the_lead_budget(monkeypatch: pytest.MonkeyPatch) -> None:
    refs, (harm, meta, log) = _harmony(monkeypatch, 2288.0)
    assert set(log["polish"]) == {"Harmony Center", "Harmony Wide"}
    for bus in log["polish"].values():
        assert list(bus) == ["harmony_pocket_eq", "harmony_comp", "harmony_deesser"]
        assert [(b["freq_hz"], b["gain_db"]) for b in bus["harmony_pocket_eq"]["bands"]] == [(2288.0, -1.8), (7500.0, -1.5)]
        assert bus["harmony_comp"]["gr_db"] == pytest.approx(K.HARMONY_COMP_TARGET_GR_DB, abs=0.5)
    # the level rule holds for the audio that is really mixed: the bus fader comes after the compressor
    loss = audibility_loss_fn(refs[0], refs[1], harm, SR, raw_vocal=refs[2])(0.0)
    fader = meta[0]["bus_fader_db"]
    assert all(m["bus_fader_db"] == fader for m in meta)
    assert loss == pytest.approx(K.HARMONY_LEAD_LOSS_DB, abs=0.05) or (fader == K.S1_FADER_MAX_DB and loss < K.HARMONY_LEAD_LOSS_DB)
    _r, (quieter, _m, _l) = _harmony(monkeypatch, 2288.0, offset_db=-6.0)
    assert null_db(harm * 10.0 ** (-6.0 / 20.0), quieter) < -60.0  # same sound, only quieter

    _r, (_h, plain, plain_log) = _harmony(monkeypatch, None)
    assert "polish" not in plain_log and "bus_fader_db" not in plain[0]


def test_harmony_deesser_keeps_the_stereo_image(monkeypatch: pytest.MonkeyPatch) -> None:
    class Deess:
        """Stand-in: takes up to 6 dB off everything above 5 kHz, more with a lower threshold."""

        def __init__(self) -> None:
            self.values: dict[str, float] = {}

        def __call__(self, audio: np.ndarray, sr: int, reset: bool = True) -> np.ndarray:
            cut = min(6.0, -0.1 * float(self.values["threshold"]))
            sos = signal.butter(2, 5000.0, "highpass", fs=sr, output="sos")
            return (audio + (10.0 ** (-cut / 20.0) - 1.0) * signal.sosfiltfilt(sos, audio)).astype(np.float32)

    monkeypatch.setattr(dsp_core, "set_vst3_param_strict", lambda plug, k, v: plug.values.__setitem__(k, v))
    monkeypatch.setattr(dsp_core, "configure_rx10_spectral_deess", lambda plug, threshold_db, **_k: plug.values.update(threshold=threshold_db))
    frames = {"s_db": 3.0, "f_sib_lo_hz": 5000.0}
    monkeypatch.setattr(dsp_core, "sibilance_frames", lambda *_a: frames)
    asked: list[float] = []

    def reduction(x: np.ndarray, y: np.ndarray, sr: int, _f: object) -> tuple[float, float, float]:
        sos = signal.butter(4, 7000.0, "highpass", fs=sr, output="sos")
        red = 10.0 * np.log10(np.mean(signal.sosfilt(sos, x) ** 2) / np.mean(signal.sosfilt(sos, y) ** 2))
        asked.append(red)
        return red, 0.0, 0.25 * red

    monkeypatch.setattr(dsp_core, "hf_reduction_db", reduction)
    x = np.stack([_band_noise(SR, 100.0, 15000.0, 1), 0.4 * _band_noise(SR, 100.0, 15000.0, 2)]).astype(np.float32)
    y, log = dsp_core._calibrate_deesser_to_excess(Deess(), x, np.zeros(SR), SR, 5400.0, residual_db=0.25, attack_guard_db=0.75)
    assert y.shape == x.shape and np.std(y[1]) < 0.5 * np.std(y[0])
    assert log["target_reduction_db"] == 2.75 and log["sibilant_reduction_db"] == pytest.approx(2.75, abs=0.3)
    m, lead_log = dsp_core._calibrate_deesser_to_excess(Deess(), x[0], np.zeros(SR), SR, 5400.0)
    assert m.shape == (SR,) and lead_log["target_reduction_db"] == 2.5  # the lead keeps its own target and guard
    assert lead_log["attack_hf_reduction_db"] <= K.JND_LEVEL_DB < log["attack_hf_reduction_db"] + 0.1


# ------------------------------------------------------------------ 4. the recipe
@pytest.mark.parametrize("name", [*OLD_PRESETS, "opus_v11_3", "carbon_v11_3"])
def test_no_recipe_waits_for_unwritten_processing(name: str) -> None:
    assert load_recipe(name).feature_flags.pending == ()


@needs_template
def test_carbon_song_file_plays_the_python_mix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    song = tmp_path / "song"
    t = np.arange(round(DUR_S * SR)) / SR
    syl = np.where((t % 0.5) < 0.38, 10.0 ** (-12.0 * ((t // 0.5) % 4 == 1) / 20.0), 0.0)
    _write(song / "x - main1.wav", (_synth_voice(SR, DUR_S) * syl).astype(np.float32))
    choir = _phrase(9, 3.0, 7.5, f0=392.0)
    _write(song / "x - harm+5.wav", _phrase(7, 2.0, 7.0, f0=330.0))
    _write(song / "x - harm suboc.wav", _phrase(8, 1.5, 6.0, f0=110.0))
    _write(song / "x - choir.wav", np.stack([choir, 0.6 * np.roll(choir, 300)]))
    _inst(song / "x - inst.wav")

    buses: dict[str, np.ndarray] = {}
    real = dsp_core._polish_harmony_group

    def spy(pp, x, bus, *a):  # type: ignore[no-untyped-def]
        y, log = real(pp, x, bus, *a)
        buses[bus] = y
        return y, log

    monkeypatch.setattr(dsp_core, "_polish_harmony_group", spy)
    want = load_recipe("carbon_v11_3")
    m5 = V11FeatureFlags.v11_2_m5().to_dict()
    res, out = _render(tmp_path, monkeypatch, **{k: v for k, v in want.feature_flags.to_dict().items() if v != m5[k]})
    assert res.plan.feature_flags == want.feature_flags and res.plan.ride_strength == want.ride_strength
    assert res.s1_issues == []
    stages = {e.get("stage"): e for e in res.stage_log}
    assert "switches_without_effect" not in stages
    assert stages["syllable_ride"]["planner"] == "carbon_backing_ride" and stages["syllable_ride"]["max_lift_db"] > 2.0
    assert "mid_body" in out["fx_meta"] and set(buses) == {"Harmony Center", "Harmony Wide"}

    s1 = SongPlayer(Path(res.song_path))
    assert all(null_db(out["lead_chain_input"], side) < -100.0 for side in s1.bus_input("Vocal Lead"))
    fader = 10.0 ** (out["harmony"][0]["bus_fader_db"] / 20.0)
    got = {
        "Vocal Bus": null_db(out["vocal_bus"], s1.output("Vocal Bus")),
        **{bus: null_db(y * fader, s1.output(bus)) for bus, y in buses.items()},
        "Main": null_db(out["master"], s1.output("メイン")),
    }
    print({k: round(v, 1) for k, v in got.items()})
    assert max(got.values()) <= -65.0

    root = sp.parse_s1_xml(sp.read_song_members(Path(res.song_path))["Devices/audiomixer.xml"])
    slots = {k: [s["plugin"] for s in v] for k, v in sp.channel_inserts(root).items()}
    assert len(slots["Harmony Center"]) == 3 and len(slots["Harmony Wide"]) == 4
    assert "Doubler" in slots["Harmony Wide"][0] and slots["Harmony Wide"][1:] == slots["Harmony Center"]
    eq, comp, deess = slots["Harmony Center"]
    assert eq == "Persistent Q" and comp == "RCompressor Stereo" and "De-ess" in deess


@pytest.mark.parametrize("name", [*OLD_PRESETS, "opus_v11_3"])
def test_other_recipes_never_reach_the_carbon_processing(name: str, monkeypatch: pytest.MonkeyPatch) -> None:
    """Renders of these presets were compared bit by bit with commit 40562bc (2026-12-25); this keeps it that way."""

    def forbidden(*_a, **_k):  # type: ignore[no-untyped-def]
        raise AssertionError(f"{name} must not use the Carbon processing")

    install_fakes(monkeypatch)
    for fn in ("plan_backing_aware_ride", "_polish_harmony_group", "_calibrate_harmony_comp"):
        monkeypatch.setattr(dsp_core, fn, forbidden)
    monkeypatch.setattr(planner, "singer_mid_band_hz", forbidden)
    recipe = builtin_recipe(name)
    plan = build_chain_plan(_with_lowmid(), V11MacroIntent(), feature_flags=recipe.feature_flags, ride_strength=recipe.ride_strength)
    assert plan.parallel_mid_band_hz is None and not any("軽め" in s for s in plan.summary_lines)
    v, b = _synth_voice(SR, DUR_S), _synth_backing(SR, DUR_S, style="dense_rock_wall")
    lanes = _lanes() if recipe.feature_flags.harmony_lanes else None
    out = dsp_core.execute_v11_chain(v, b, SR, _with_lowmid(), plan, cue_weights=DistanceCueWeights(), harmony_lanes=lanes)
    assert all("bus_fader_db" not in m for m in out["harmony"])
