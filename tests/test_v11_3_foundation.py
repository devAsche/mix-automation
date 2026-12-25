"""v11.3 stage 1: smart intake, diagnosis cache, plugin reuse, recipes and the new Studio One graph pieces."""

from __future__ import annotations

import os
from dataclasses import fields, replace
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from mix_automation.v8 import s1_export as v8_s1
from mix_automation.v11 import dsp_core
from mix_automation.v11 import engine as v11_engine
from mix_automation.v11 import models as v11_models
from mix_automation.v11.analyzer import diagnose_song
from mix_automation.v11.models import (
    V11_2_FLAG_NAMES,
    V11_3_FLAG_NAMES,
    V11_3_PENDING_FLAGS,
    DistanceCueWeights,
    SongDiagnosis,
    V11FeatureFlags,
    V11MacroIntent,
    V11RenderResult,
)
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.cache import (
    diagnose_song_cached,
    diagnosis_from_json,
    diagnosis_key,
    diagnosis_to_json,
)
from mix_automation.v11_2.intake import resolve_song_intake
from mix_automation.v11_2.parallel import solve_return_fader
from mix_automation.v11_2.recipes import available_recipes, builtin_recipe, load_recipe
from mix_automation.v11_2.ride import (
    RidePlan,
    raw_track_lane_db,
    raw_track_trim_db,
    ride_automation_points,
)
from tests.s1_song_player import FakePlugin, SongPlayer, install_fakes, null_db
from tests.test_v11_core import _synth_backing, _synth_voice

SR = 44100
RAW = Path(__file__).resolve().parents[1] / "data" / "raw"
DUR_S = 8.0


# ------------------------------------------------------------------ smart intake
def _phrase(seed: int, start_s: float, end_s: float, total_s: float = DUR_S, f0: float = 220.0) -> np.ndarray:
    """A sung phrase between ``start_s`` and ``end_s``; another seed is another take (uncorrelated waveform)."""
    rng = np.random.default_rng(seed)
    t = np.arange(round(total_s * SR)) / SR
    vib = 2.0 * np.pi * np.cumsum(f0 * (1.0 + 0.01 * np.sin(2.0 * np.pi * (5.0 + rng.uniform(0, 1)) * t + rng.uniform(0, 6)))) / SR
    x = sum(np.sin(k * vib + rng.uniform(0, 6)) / k for k in range(1, 12)) * (0.6 + 0.4 * np.sin(2.0 * np.pi * rng.uniform(2.0, 3.0) * t))
    return (0.08 * x * ((t >= start_s) & (t < end_s))).astype(np.float32)


def _write(path: Path, x: np.ndarray, *, age_s: float = 0.0) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), x.T if x.ndim == 2 else x, SR, subtype="PCM_24")
    stamp = 1.7e9 - age_s
    os.utime(path, (stamp, stamp))
    return path


def _inst(path: Path) -> Path:
    return _write(path, _synth_backing(SR, DUR_S, style="bright_diffuse_ballad"))


def _names(rows: list[dict]) -> list[str]:
    return sorted(r["file"] for r in rows)


def test_intake_drops_the_second_export_of_one_recording(tmp_path: Path) -> None:
    song = tmp_path / "song"
    _inst(song / "x - inst.wav")
    _write(song / "stems/x - main1.wav", _phrase(1, 1.0, 6.0))
    choir = _phrase(2, 2.0, 6.0, f0=330.0)
    wide = np.stack([choir, np.roll(choir, 90)])
    # the mono copy is quieter and 20 ms late: still the same recording
    _write(song / "stems/x - choir1.wav", wide)
    _write(song / "stems/xmono - choir1.wav", 0.5 * np.roll(np.mean(wide, axis=0), round(0.020 * SR)))
    dual = _phrase(3, 2.0, 6.0, f0=440.0)
    dither = np.random.default_rng(0).normal(0.0, 1e-6, dual.size).astype(np.float32)
    _write(song / "stems/x - harm1.wav", dual)
    _write(song / "stems/xst - harm1.wav", np.stack([dual, dual + dither]))

    b = resolve_song_intake(song)
    rep = b.intake_report
    # genuine stereo beats mono; a dithered dual-mono export is not genuine stereo, so the shorter name wins
    assert _names(rep["dropped_duplicates"]) == ["xmono - choir1.wav", "xst - harm1.wav"]
    assert rep["harmony_files"] == ["x - choir1.wav", "x - harm1.wav"]
    assert [lane.stereo for lane in b.harmony_lanes] == [True, False]
    assert len(resolve_song_intake(song, smart=False).harmony_lanes) == 4


@pytest.mark.parametrize("evidence", ["revision_marker", "newer_files"])
def test_intake_keeps_one_coherent_take(tmp_path: Path, evidence: str) -> None:
    song = tmp_path / "song"
    _inst(song / "x - inst.wav")
    old, new = ("x - main 1.wav", "x - main 2.wav"), ("x retake - main 1.wav", "x retake - main 2.wav")
    if evidence == "newer_files":
        new = ("x - main1.wav", "x - main2.wav")  # only the space differs, as in demon's shot
    age = 86400.0 if evidence == "newer_files" else 0.0
    spans = ((0.5, 3.0), (3.5, 7.0))
    for i, (a, z) in enumerate(spans):
        _write(song / old[i], 2.0 * _phrase(10 + i, a, z), age_s=age)  # the old take is louder: level must not decide
        _write(song / new[i], _phrase(20 + i, a + 0.05, z))
    b = resolve_song_intake(song)
    assert sorted(b.intake_report["lead_files"]) == sorted(new)
    assert _names(b.intake_report["dropped_alt_takes"]) == sorted(old)
    assert {r["decided_by"] for r in b.intake_report["dropped_alt_takes"]} == {evidence}
    assert not b.intake_report["warnings"]
    want = _phrase(20, 0.55, 3.0) + _phrase(21, 3.55, 7.0)
    assert null_db(want, b.lead_mono) < -40.0


def test_intake_retake_of_one_phrase_keeps_the_rest_of_the_old_take(tmp_path: Path) -> None:
    song = tmp_path / "song"
    _inst(song / "x - inst.wav")
    _write(song / "x - main 1.wav", _phrase(1, 0.5, 3.0), age_s=86400.0)
    _write(song / "x - main 2.wav", _phrase(2, 3.5, 7.0), age_s=86400.0)
    _write(song / "x - main2.wav", _phrase(3, 3.5, 7.0))
    assert sorted(resolve_song_intake(song).intake_report["lead_files"]) == ["x - main 1.wav", "x - main2.wav"]


def test_intake_without_evidence_takes_the_louder_and_says_so(tmp_path: Path) -> None:
    song = tmp_path / "song"
    _inst(song / "x - inst.wav")
    _write(song / "x - サビ(2).wav", 0.2 * _phrase(1, 1.0, 6.0))
    _write(song / "x - 落ち.wav", _phrase(2, 1.0, 6.0))
    _write(song / "x - main.wav", np.zeros(round(DUR_S * SR), dtype=np.float32))
    rep = resolve_song_intake(song).intake_report
    assert rep["lead_files"] == ["x - 落ち.wav"]
    assert rep["dropped_silent"] == ["x - main.wav"]
    assert len(rep["warnings"]) == 1 and "double" in rep["warnings"][0]


def test_intake_named_double_is_a_lane_not_a_second_lead(tmp_path: Path) -> None:
    song = tmp_path / "song"
    _inst(song / "x - inst.wav")
    _write(song / "x - main.wav", _phrase(1, 1.0, 6.0))
    _write(song / "x - main dbl.wav", _phrase(2, 1.0, 6.0))
    b = resolve_song_intake(song)
    assert b.intake_report["lead_files"] == ["x - main.wav"]
    assert [lane.role for lane in b.harmony_lanes] == ["double"]
    assert null_db(_phrase(1, 1.0, 6.0), b.lead_mono) < -40.0


def test_intake_finds_the_off_vocal_by_its_sound(tmp_path: Path) -> None:
    song = tmp_path / "song"
    backing = _inst(song / "katsuairon_bs+chromatics+prcs.wav")
    _write(song / "dev - メイン.wav", _phrase(1, 0.5, 3.0))
    _write(song / "dev - １A.wav", _phrase(2, 3.5, 7.0))
    _inst(song / "song_自mix.wav")  # finished mixes are never the backing track
    rep = resolve_song_intake(song).intake_report
    assert rep["inst_path"] == str(backing) and rep["inst_found_by"] == "sound"
    assert sorted(rep["lead_files"]) == ["dev - メイン.wav", "dev - １A.wav"]

    # two possible files: stop and name them
    _inst(song / "another.wav")
    with pytest.raises(FileNotFoundError, match="more than one") as e:
        resolve_song_intake(song)
    assert "another.wav" in str(e.value) and "katsuairon" in str(e.value)

    # only the released song (it contains the original singer): stop
    (song / "another.wav").unlink()
    backing.rename(song / "Song feat. Singer.wav")
    with pytest.raises(FileNotFoundError, match="released song"):
        resolve_song_intake(song)


@pytest.mark.skipif(not RAW.is_dir() or len(list(RAW.iterdir())) < 3, reason="local songs not present")
@pytest.mark.parametrize("name", ["渇愛論Ⅱ", "シックスフィートアンダー", "demon's shot", "エバ", "心做し", "ラブ&デストロイ", "snow mile", "Fall in Love"])
def test_all_local_songs_pass_intake(name: str) -> None:
    song = RAW / name
    if not song.is_dir():
        pytest.skip(f"{name} not present")
    b = resolve_song_intake(song, with_harmony=False)
    rep = b.intake_report
    assert b.lead_mono.size == b.inst_stereo.shape[1] and np.any(b.lead_mono)
    if name == "渇愛論Ⅱ":
        assert Path(rep["inst_path"]).name == "katsuairon_bs+chromatics+prcs.wav"
    if name == "シックスフィートアンダー":
        assert len(rep["dropped_duplicates"]) == 11 and len(rep["harmony_files"]) == 14
    if name == "demon's shot":
        assert [f.rsplit(" - ", 1)[1] for f in rep["lead_files"]] == ["main1.wav", "main2.wav"]
    if name == "エバ":
        assert all("修正後" in f for f in rep["lead_files"]) and len(rep["lead_files"]) == 3


# ------------------------------------------------------------------ diagnosis cache
def _diag() -> SongDiagnosis:
    if not _DIAG:
        _DIAG.append(diagnose_song(_synth_voice(SR, DUR_S), _synth_backing(SR, DUR_S), SR, song_name="s", tempo_bpm=120.0))
    return _DIAG[0]


_DIAG: list[SongDiagnosis] = []


def test_diagnosis_round_trip_is_exact() -> None:
    voc = replace(
        _diag().vocal,
        resonance_peaks_hz=((412.3, 3.1), (1 / 3, 2.7)),
        fixed_resonance_peaks_hz=((880.0, 1.05),),
    )
    d = replace(_diag(), vocal=voc)
    back = diagnosis_from_json(diagnosis_to_json(d))
    assert back == d
    assert isinstance(back.notes, tuple) and isinstance(back.vocal.fixed_resonance_peaks_hz[0], tuple)
    # stored values keep their type too: a float32 left in the diagnosis would compute differently after a reload
    for part, stored in ((d.vocal, back.vocal), (d.backing, back.backing)):
        for f in fields(part):
            assert not isinstance(getattr(part, f.name), np.float32), f.name
            assert getattr(part, f.name) == getattr(stored, f.name)


def test_diagnosis_cache_hits_only_the_same_audio(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake(lead, inst, sr, *, song_name):  # type: ignore[no-untyped-def]
        calls.append(song_name)
        return replace(_diag(), song_name=song_name)

    lead, inst = _phrase(1, 1.0, 5.0), np.zeros((2, 1000), dtype=np.float32)
    a = diagnose_song_cached(fake, lead, inst, SR, "s", tmp_path)
    assert diagnose_song_cached(fake, lead, inst, SR, "s", tmp_path) == a and calls == ["s"]
    one_sample = lead.copy()
    one_sample[SR] += 1e-4
    assert diagnosis_key(one_sample, inst, SR, "s") != diagnosis_key(lead, inst, SR, "s")
    diagnose_song_cached(fake, one_sample, inst, SR, "s", tmp_path)
    diagnose_song_cached(fake, lead, inst, SR, "other", tmp_path)
    diagnose_song_cached(fake, lead, inst, SR, "s", None)
    assert calls == ["s", "s", "other", "s"]
    for p in tmp_path.glob("*.json"):
        p.write_text("{", encoding="utf-8")  # damaged file: made again
    assert diagnose_song_cached(fake, lead, inst, SR, "s", tmp_path) == a and len(calls) == 5


# ------------------------------------------------------------------ plugin reuse
def test_persistent_q_is_loaded_once_and_comes_back_clean(monkeypatch: pytest.MonkeyPatch) -> None:
    install_fakes(monkeypatch)
    pool = dsp_core.PluginPool()
    a, _ = pool.acquire("persistent_q")
    dsp_core._configure_persistent_q_bands(a, hpf_hz=100.0, bands=[{"freq_hz": 3000.0, "gain_db": -3.0, "q": 2.0}])
    b, _ = pool.acquire("persistent_q")
    assert b is a and b.values == {}
    assert pool.acquire("phoenix_verb")[0] is not pool.acquire("phoenix_verb")[0]
    assert FakePlugin.loads == ["persistent_q", "phoenix_verb", "phoenix_verb"]
    old = dsp_core.PluginPool(fast_pq_reuse=False)
    assert old.acquire("persistent_q")[0] is not old.acquire("persistent_q")[0]
    # a role instance is separate from the shared one
    assert pool.acquire_role("waves_rcomp", "r")[0] is not pool.acquire("waves_rcomp")[0]
    assert pool.acquire_role("waves_rcomp", "r")[0] is pool.acquire_role("waves_rcomp", "r")[0]


# ------------------------------------------------------------------ flags and recipes
def test_new_switches_are_off_in_every_older_preset() -> None:
    presets = (V11FeatureFlags(), V11FeatureFlags.legacy_v11_0(), V11FeatureFlags.v11_2_base(), V11FeatureFlags.v11_2_m5())
    for f in presets:
        assert not any(getattr(f, n) for n in V11_3_FLAG_NAMES)
        assert V11FeatureFlags.from_dict(f.to_dict()) == f
        assert all(isinstance(v, bool) for v in f.to_dict().values())
    assert V11_3_PENDING_FLAGS == () and set(V11_3_FLAG_NAMES) <= set(V11_2_FLAG_NAMES)
    on = {k for k, v in V11FeatureFlags.v11_2_base().to_dict().items() if v}
    assert on == {
        "dynamic_lowmid_tamer", "onset_based_comp1_attack", "space_anchor_version_align", "graph_first_parity",
        "formant_aware_resonance", "deesser_target_calibration", "hpf_jnd_rule", "harmony_lanes",
        "harmony_role_staging", "harmony_level_budget",
    }  # fmt: skip


@pytest.mark.parametrize("name", ["v11_0", "v11_2_base", "v11_2_m5", "opus_v11_3", "carbon_v11_3"])
def test_recipe_files_match_the_built_in_presets(name: str) -> None:
    assert load_recipe(name) == builtin_recipe(name)


def test_recipe_presets_and_errors(tmp_path: Path) -> None:
    assert load_recipe("v11_0").feature_flags == V11FeatureFlags.legacy_v11_0()
    assert load_recipe("v11_1").feature_flags == V11FeatureFlags()
    assert load_recipe("v11_2_base").feature_flags == V11FeatureFlags.v11_2_base()
    assert load_recipe("v11_2_m5").feature_flags == V11FeatureFlags.v11_2_m5()
    assert {"opus_v11_3", "carbon_v11_3"} <= set(available_recipes())
    p = tmp_path / "mine.toml"
    p.write_text('ride_strength = 0.5\n[flags]\nsyllable_ride = true\n[params.parallel_mid]\nreturn_rel_db = -9.0\n', encoding="utf-8")
    mine = load_recipe("mine", tmp_path)
    assert mine.feature_flags == replace(V11FeatureFlags.legacy_v11_0(), syllable_ride=True)
    assert (mine.name, mine.ride_strength, mine.extra_params) == ("mine", 0.5, {"parallel_mid": {"return_rel_db": -9.0}})
    assert load_recipe(str(p)) == mine
    with pytest.raises(ValueError, match="unknown recipe"):
        load_recipe("nope", tmp_path)
    p.write_text("[flags]\nsylable_ride = true\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sylable_ride"):
        load_recipe("mine", tmp_path)
    p.write_text("[flags]\nsyllable_ride = 1\n", encoding="utf-8")
    with pytest.raises(ValueError, match="true or false"):
        load_recipe("mine", tmp_path)


def test_recipe_excludes_the_preset_options() -> None:
    from typer.testing import CliRunner

    from mix_automation.cli import app

    res = CliRunner().invoke(app, ["v11-mix", "x", "--recipe", "v11_0", "--v11-1"])
    assert res.exit_code != 0


# ------------------------------------------------------------------ ride lane
def test_ride_points_play_back_as_the_planned_curve() -> None:
    t = np.array([-0.01, 0.3, 0.9, 0.91, 1.4, 1.4, 2.0, 2.01])
    g = np.array([0.0, 4.0, 4.0, -5.0, -5.0, 12.5, 12.5, 0.0])
    pts = ride_automation_points(t, g)
    pt, pg = np.asarray(pts).T
    assert pt[0] == 0.0 and np.all(np.diff(pt) > 0.0)
    assert np.max(np.abs(np.diff(pg))) <= K.ENV_MAX_STEP_DB + 1e-6
    ts = np.linspace(0.0, 2.5, 20001)
    away = np.min(np.abs(ts[:, None] - np.array([1.4, 1.402])), axis=1) > 0.005  # the jump became a 2 ms ramp
    want = np.interp(ts, t, g, left=0.0, right=0.0)
    assert np.max(np.abs(np.interp(ts, pt, pg) - want)[away]) < 0.1
    # straight in dB or straight in fader value: the same curve within 0.06 dB
    lin = 20.0 * np.log10(np.interp(ts, pt, 10.0 ** (pg / 20.0)))
    assert np.max(np.abs(lin - np.interp(ts, pt, pg))) < 0.06

    trim = raw_track_trim_db(pts)
    lane = raw_track_lane_db(pts, trim)
    assert trim == pytest.approx(12.5 + 3.0103 - 10.0)
    assert max(v for _t, v in lane) <= K.S1_FADER_MAX_DB + 1e-9
    assert raw_track_trim_db([(0.0, 3.0)]) == 0.0
    assert ride_automation_points(np.zeros(0), np.zeros(0)) == []


# ------------------------------------------------------------------ parallel return
def test_return_fader_keeps_the_sum_free_of_dips() -> None:
    band = K.PARALLEL_MID_BAND_HZ
    x = np.random.default_rng(0).normal(0.0, 0.05, SR * 4)
    act = np.ones(x.size, dtype=bool)
    fader, info = solve_return_fader(x, x, SR, band, -12.0, act)
    assert fader == pytest.approx(-12.0, abs=0.05) and not info["limited_by_phase_dip"]
    assert info["band_gain_db"] == pytest.approx(20.0 * np.log10(1.0 + 10.0 ** (-12.0 / 20.0)), abs=0.05)
    flipped, info = solve_return_fader(x, -x, SR, band, -12.0, act)
    assert info["limited_by_phase_dip"] and flipped < -18.0

    def band_passed(order: int) -> np.ndarray:
        y = signal.sosfilt(signal.butter(2, band[0], "highpass", fs=SR, output="sos"), x)
        for _ in range(2):
            y = signal.sosfilt(signal.butter(order, band[1], "lowpass", fs=SR, output="sos"), y)
        return y

    # two 12 dB/oct low-passes turn the band edge by 180 degrees: -9 dB would dip by 1.9 dB, so the fader gives way
    _f, info = solve_return_fader(x, band_passed(2), SR, band, -9.0, act)
    assert info["limited_by_phase_dip"] and info["return_rel_db"] < -12.0
    assert info["sum_dip_db"] == pytest.approx(-K.JND_SPECTRAL_RIPPLE_DB, abs=0.02)
    # two 6 dB/oct low-passes (FX Mid Body) do not
    _f, info = solve_return_fader(x, band_passed(1), SR, band, -9.0, act)
    assert not info["limited_by_phase_dip"] and info["return_rel_db"] == pytest.approx(-9.0, abs=0.02)


# ------------------------------------------------------------------ Studio One graph = Python render
needs_template = pytest.mark.skipif(not Path(v8_s1.TEMPLATE_SONG).exists(), reason="Studio One template not present")


def _known_ride(x: np.ndarray, sr: int, strength: float) -> RidePlan:
    """One gain per 0.5 s syllable: +12 dB on the weak ones (beyond the fader top once the pan law is added)."""
    gains = np.array([12.0 if i % 4 == 1 else (-3.0, 1.0)[i % 2] for i in range(int(DUR_S / 0.5))])
    start = np.arange(gains.size) * 0.5
    t = np.stack([start + 0.01, start + 0.39], axis=1).ravel()
    return RidePlan(strength, t, np.repeat(gains, 2), gains, np.zeros(gains.size, dtype=int), 0.0, {})


def _render(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, **flags: bool) -> tuple[V11RenderResult, dict]:
    """run_v11_song on a small synthetic song with stand-in plugins; returns the result and the raw chain output."""
    install_fakes(monkeypatch)
    monkeypatch.setattr(dsp_core, "plan_syllable_ride", _known_ride)
    song = tmp_path / "song"
    if not song.exists():
        t = np.arange(round(DUR_S * SR)) / SR
        syl = np.where((t % 0.5) < 0.38, 10.0 ** (-12.0 * ((t // 0.5) % 4 == 1) / 20.0), 0.0)  # every 4th syllable is weak
        _write(song / "x - main1.wav", (_synth_voice(SR, DUR_S) * syl).astype(np.float32))
        _write(song / "x - harm+5.wav", _phrase(7, 2.0, 7.0, f0=330.0))
        _inst(song / "x - inst.wav")
    d = _diag()
    diag = replace(
        d,
        vocal=replace(d.vocal, crest_db=13.0, micro_dyn_p90_p10_db=9.0, macro_swing_p95_p15_db=14.0, harmonic_density=0.3),
        backing=replace(d.backing, packing_density=0.8, harmonic_grit=0.8, backing_archetype="warm_band"),
    )
    kept: dict = {}
    real = dsp_core.execute_v11_chain

    def spy(*a, **k):  # type: ignore[no-untyped-def]
        kept.update(real(*a, **k))
        return kept

    monkeypatch.setattr(v11_engine, "execute_v11_chain", spy)
    res = v11_engine.run_v11_song(
        song,
        tmp_path / "out" / ("_".join(sorted(flags)) or "base"),
        intent=V11MacroIntent(saturation_drive=0.6),
        cue_weights=DistanceCueWeights(),
        precomputed_diag=diag,
        feature_flags=replace(V11FeatureFlags.v11_2_m5(), **flags),
        ride_strength=1.0,
    )
    assert res.s1_issues == []
    assert res.plan.saturation_enabled and res.plan.comp_stage_count == 3
    return res, kept


@needs_template
@pytest.mark.parametrize(
    "flags",
    [
        {},
        {"non_destructive_ride_s1": True},
        {"parallel_mid_sat": True},
        {"non_destructive_ride_s1": True, "parallel_mid_body": True},
    ],
    ids=["printed_ride", "raw_track_ride", "mid_sat", "raw_track_ride_mid_body"],
)
def test_exported_song_plays_the_python_mix(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, flags: dict[str, bool]) -> None:
    res, out = _render(tmp_path, monkeypatch, **flags)
    s1 = SongPlayer(Path(res.song_path))
    on_bus = bool(flags.get("non_destructive_ride_s1"))
    lead_label = "Vocal Lead" if on_bus else "Vocal Lead (v11)"
    lead_in = s1.bus_input(lead_label)
    # what enters the first insert: exact on both sides (24-bit file, no level offset from the pan law)
    assert all(null_db(out["lead_chain_input"], side) < -100.0 for side in lead_in)
    assert (len(lead_in) == 2) == on_bus
    # The older faders are rendered unrounded and exported with 0.01 dB steps, which limits the null to about -60 dB
    assert null_db(out["vocal_bus"], s1.output("Vocal Bus")) < -55.0
    assert null_db(out["master"], s1.output("メイン")) < -55.0


@needs_template
def test_raw_track_ride_equals_the_printed_ride(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    printed_res, printed = _render(tmp_path, monkeypatch)
    printed_mix = printed["master"].copy()
    res, out = _render(tmp_path, monkeypatch, non_destructive_ride_s1=True)
    assert out["lead_on_bus"] and not printed["lead_on_bus"]
    # same ride up to the 0.08 dB point simplification
    assert null_db(printed["lead_chain_input"], out["lead_chain_input"]) < -38.0
    assert null_db(printed_mix, out["master"]) < -30.0
    # the mono pan law no longer sits between the lead and the bus: the bus fader is 3.01 dB lower for the same mix
    assert printed["vocal_bus_fader_db"] - out["vocal_bus_fader_db"] == pytest.approx(3.01, abs=0.1)

    s1 = SongPlayer(Path(res.song_path))
    raw, _ = sf.read(str(s1.wav[s1.by_label["Vocal Raw"]]))
    trim = out["ride"]["raw_track"]["trim_db"]
    assert trim == pytest.approx(12.0 + 3.0103 - 10.0)  # lifts beyond the fader top move into the WAV as a constant
    assert max(g for _t, g in s1.lanes[s1.by_label["Vocal Raw"]]) <= K.S1_FADER_MAX_DB + 1e-6
    assert null_db(out["lead_staged"] * 10.0 ** (trim / 20.0), raw) < -100.0  # the take itself: no ride inside
    assert "Vocal Lead (no ride, backup)" not in s1.by_label
    # the lane reads the same whether Studio One draws between points in dB or in fader value
    other = SongPlayer(Path(res.song_path), lane_law="fader")
    assert null_db(s1.bus_input("Vocal Lead"), other.bus_input("Vocal Lead")) < -45.0
    # stereo bus: no mono-only plugin variants
    used = [e["plugin"] for e in res.stage_log if e.get("role") in ("peak_catcher", "output_dyn_leveler")]
    assert used and not any(k.endswith("_mono") for k in used)
    # Distance automation is on the bus itself, in a folder track bound to it
    uid = s1.by_label["Vocal Lead"]
    assert s1.lanes[uid] and s1.channels[uid].tag == "AudioGroupChannel"
    assert printed_res.song_path != res.song_path


@needs_template
def test_parallel_buses_take_the_saturator_off_the_lead(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from mix_automation.v8 import s1_preset as sp

    def slots(res: V11RenderResult) -> dict[str, list[str]]:
        root = sp.parse_s1_xml(sp.read_song_members(Path(res.song_path))["Devices/audiomixer.xml"])
        return {k: [s["plugin"] for s in v] for k, v in sp.channel_inserts(root).items()}

    def is_sat(name: str) -> bool:
        return name in ("Saturation Knob", "TDR VOS SlickEQ")

    base, _ = _render(tmp_path, monkeypatch)
    assert any(map(is_sat, slots(base)["Vocal Lead (v11)"]))

    sat, out = _render(tmp_path, monkeypatch, parallel_mid_sat=True)
    s = slots(sat)
    assert not any(map(is_sat, s["Vocal Lead (v11)"]))
    assert [is_sat(p) for p in s["FX Mid Sat"]] == [False, True, False] and s["FX Mid Sat"][0] == s["FX Mid Sat"][2] == "Persistent Q"
    m = out["fx_meta"]["mid_sat"]
    assert 0.0 < m["band_gain_db"] < 3.0 and m["sum_dip_db"] >= -K.JND_SPECTRAL_RIPPLE_DB - 0.02

    # both switches: one bus, saturator inside the compressed path
    both, out = _render(tmp_path, monkeypatch, parallel_mid_sat=True, parallel_mid_body=True)
    s = slots(both)
    assert "FX Mid Sat" not in s and len(s["FX Mid Body"]) == 4 and s["FX Mid Body"][1] == "RCompressor Stereo"
    assert [is_sat(p) for p in s["FX Mid Body"]] == [False, False, True, False]
    assert out["fx_meta"]["mid_body"]["comp"]["gr_db"] == pytest.approx(K.PARALLEL_BODY_TARGET_GR_DB, abs=1.0)


@needs_template
def test_recipe_and_intake_are_written_to_the_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(v11_models, "V11_3_PENDING_FLAGS", ("light_serial_comp",))  # as if it were not written yet
    res, _out = _render(tmp_path, monkeypatch, smart_intake=True, light_serial_comp=True)
    stages = {e.get("stage"): e for e in res.stage_log}
    assert stages["smart_intake"]["intake_report"]["lead_files"] == ["x - main1.wav"]
    assert stages["switches_without_effect"]["not_implemented_yet"] == ["light_serial_comp"]
    assert "FX Mid Sat" not in str(res.plan.summary_lines)
