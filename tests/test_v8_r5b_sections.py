"""R5b 1': SectionMap, r5b chain hooks, section excerpts / "sec" feature, and R5 bit-identity."""

from __future__ import annotations

import hashlib

import numpy as np
import pytest

from mix_automation.v8 import chain, match, sections
from mix_automation.v8.knobs import KNOB_SPEC_MAP, V8Knobs, load_knobs

SR = 44100


def _phrases(spans_levels, dur_s, sr=SR, f0=220.0):
    """Harmonic 'voice' with phrases (a, b, gain) and silence elsewhere."""
    t = np.arange(int(dur_s * sr)) / sr
    x = np.zeros_like(t)
    tone = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
    for a, b, g in spans_levels:
        m = (t >= a) & (t < b)
        x[m] = g * tone[m]
    return (0.1 * x).astype(np.float32)


# ---------------------------------------------------------------- SectionMap


def _map(tempo=120.0):
    # verse 0-10 s (level 1), chorus 10-20 s (level 2 = +6 dB), verse 20-30 s; pauses 9.6-10.4 and 19.6-20.4
    lead = _phrases([(0.5, 9.6, 1.0), (10.4, 19.6, 2.0), (20.4, 29.5, 1.0)], 30.0)
    spans = [(0.0, 10.0, "01_Verse_PreChorus"), (10.0, 20.0, "02_Chorus"), (20.0, 30.0, "03_Verse_PreChorus")]
    return lead, sections.build_section_map_from_spans(lead, SR, tempo, spans)


def test_section_type_labels():
    assert sections.section_type("03_Chorus") == "chorus"
    assert sections.section_type("02_Verse_PreChorus") == "verse"
    assert sections.section_type("05_Quiet_Bridge_Verse") == "quiet"
    assert sections.section_type("01_Instrumental") is None


def test_trims_weighted_mean_zero_clip_and_restore():
    trim, restore, lref = sections.trims([-20.0, -14.0, None, -20.0], [10.0, 5.0, 3.0, 5.0])
    assert lref == pytest.approx((-20 * 10 - 14 * 5 - 20 * 5) / 20)
    w = np.array([10.0, 5.0, 5.0])
    assert np.sum(w * np.array([trim[0], trim[1], trim[3]])) == pytest.approx(0.0, abs=1e-9)
    assert trim[2] == 0.0 and restore[2] == 0.0
    assert all(abs(r) <= sections.RESTORE_MAX_DB for r in restore)
    assert restore[1] == pytest.approx(min(-trim[1], 1.5)) or restore[1] == pytest.approx(max(-trim[1], -1.5))
    big, _, _ = sections.trims([-40.0, -10.0], [1.0, 1.0])
    assert big == [sections.TRIM_MAX_DB, -sections.TRIM_MAX_DB]


def test_build_map_levels_trim_and_snap():
    lead, sm = _map()
    s = sm.sections
    assert [x["type"] for x in s] == ["verse", "chorus", "verse"]
    assert s[1]["level_db"] - s[0]["level_db"] == pytest.approx(6.0, abs=0.3)
    assert s[1]["trim_db"] < 0 < s[0]["trim_db"]
    assert all(abs(x["restore_db"]) <= 1.5 for x in s)
    # boundaries at 10 / 20 s already sit inside pauses (9.6-10.4, 19.6-20.4) -> not moved
    for b in sm.info["boundaries"]:
        assert b["snapped_s"] == pytest.approx(b["raw_s"])
    assert sm.type_idx.dtype == np.int8 and set(np.unique(sm.type_idx)) == {0, 1}
    assert len(sm.chorus_env) == len(sm.trim_db) == len(lead)


def test_ramp_is_one_beat_centred():
    _, sm = _map(tempo=120.0)  # 1 beat = 0.5 s
    b = sm.info["boundaries"][0]["snapped_s"]  # 10.0
    env = sm.chorus_env
    rising = np.flatnonzero((env > 1e-6) & (env < 1 - 1e-6))
    first = rising[rising < 15 * SR]
    assert (first[-1] - first[0] + 1) / SR == pytest.approx(0.5, abs=2 / SR * 50)
    assert (first[0] + first[-1]) / 2 / SR == pytest.approx(b, abs=0.01)


def test_head_env_starts_at_chorus_onset():
    _, sm = _map()
    on = sm.info["chorus_head_onsets_s"][0]
    assert on == pytest.approx(10.4, abs=0.05)
    i_on = round(on * SR)
    assert sm.head_env[i_on + int(0.5 * SR)] == pytest.approx(1.0)
    assert sm.head_env[i_on + int(1.5 * SR) + int(0.35 * SR)] == 0.0
    assert sm.head_env[i_on - int(0.1 * SR)] == 0.0


def test_ramped_steps_and_snap_unit():
    y = sections.ramped_steps([0.0, 2.0], [1.0], 2 * SR, SR, 0.0)
    assert y[SR - 1] == 0.0 and y[SR] == 2.0
    assert sections.snap_boundaries([10.0], [(13.5, 14.0)], 0.5) == [10.0]  # pause > 3 s away
    assert sections.snap_boundaries([10.0], [(11.0, 12.0)], 0.5) == [pytest.approx(11.0)]  # before: pause start
    assert sections.snap_boundaries([13.0], [(11.0, 12.0)], 0.5) == [pytest.approx(11.9)]  # after: onset - 0.1
    assert sections.snap_boundaries([10.5], [(10.0, 30.0)], 0.5) == [10.5]  # inside: stays
    # a move that would leave the next section < 5.5 s is not made
    assert sections.snap_boundaries([10.0, 14.0], [(11.0, 12.0)], 0.5) == [10.0, 14.0]


# ---------------------------------------------------------------- chain hooks without plugins


def test_section_post_identity_and_gain():
    _, sm = _map()
    x = np.ones(sm.n, np.float32)
    log = chain.StageLog()
    assert chain.section_post(x, None, V8Knobs(), log) is x
    assert chain.section_post(x, sm, V8Knobs(), log) is x
    y = chain.section_post(x, sm, V8Knobs(fader_chorus_db=1.0), log)
    assert y[15 * SR] == pytest.approx(10 ** (1 / 20), rel=1e-5) and y[5 * SR] == pytest.approx(1.0)


# ---------------------------------------------------------------- knobs / objective helpers


def test_log_knobs_roundtrip_and_bounds():
    k = V8Knobs(rcomp_attack=16.0, rcomp_release=160.0)
    names = ("rcomp_attack", "rcomp_release", "rcomp_ratio")
    u = match.to_unit(k, names)
    s = KNOB_SPEC_MAP["rcomp_attack"]
    assert u[0] == pytest.approx(np.log(16.0 / s.lo) / np.log(s.hi / s.lo))
    back = match.from_unit(u, names, V8Knobs())
    assert back.rcomp_attack == pytest.approx(16.0) and back.rcomp_release == pytest.approx(160.0)
    lo = match.from_unit(np.zeros(3), names, V8Knobs())
    assert lo.rcomp_attack == s.lo
    assert len(match.STAGE_A_R5B) == 12
    load_knobs(None, match.from_unit(np.ones(3), names, V8Knobs()).to_dict())


def test_fader_penalty():
    assert match.fader_penalty(V8Knobs()) == 0.0
    assert match.fader_penalty(V8Knobs(fader_chorus_db=1.5, fader_quiet_db=-1.5)) == pytest.approx(1.0)


def test_section_windows_pick_densest_free_window():
    dt = match.FRAME_DT
    n = int(60 / dt)
    main = np.zeros(n, bool)
    main[int(32 / dt):int(38 / dt)] = True  # chorus 30-45 s: dense 32-38 s
    main[int(12 / dt):int(15.5 / dt)] = True  # verse 5-25 s: 3.5 s
    main[int(50 / dt):int(51 / dt)] = True  # quiet 47-57 s: 1 s -> dropped
    secs = [{"type": "verse", "t0": 5.0, "t1": 25.0}, {"type": "chorus", "t0": 30.0, "t1": 45.0},
            {"type": "quiet", "t0": 47.0, "t1": 57.0}]
    allw = match.section_windows(secs, main, 60.0, existing=[match.Region(9.0, 11.0)])
    by = {w["type"]: w for w in allw if "dropped" not in w}
    assert set(by) == {"verse", "chorus"}
    assert [w["type"] for w in allw if "dropped" in w] == ["quiet"]
    assert by["chorus"]["region"].t0 == pytest.approx(32.0, abs=0.05) and by["chorus"]["main_s"] == pytest.approx(6.0, abs=0.05)
    rv = by["verse"]["region"]
    assert not (rv.t0 < 11.0 and 9.0 < rv.t1) and by["verse"]["main_s"] == pytest.approx(3.5, abs=0.05)


def test_sec_feature_direction():
    regs = (match.Region(2.0, 8.0), match.Region(12.0, 18.0))
    lay = match.Layout(regs)
    rng = np.random.default_rng(0)
    inst = rng.standard_normal((2, lay.n)) * 0.05
    voice = rng.standard_normal((2, lay.n)) * 0.05
    voice[:, lay.eval_slices()[1]] *= 10 ** (3 / 20)  # chorus window +3 dB
    frames = {0: np.arange(int(2.0 * SR / 512), int(8.0 * SR / 512)), 1: np.arange(int(12.0 * SR / 512), int(18.0 * SR / 512))}
    spec = {"verse": (0, match.section_offsets(regs[0], frames[0])), "chorus": (1, match.section_offsets(regs[1], frames[1]))}
    sec = match.section_kvi_rel(voice, inst, lay, spec)
    assert sec[0] == pytest.approx(3.0, abs=0.2) and np.isnan(sec[1])
    assert match.term_raw({"sec": sec}, {"sec": np.array([1.0, np.nan])}, ("sec",))["sec"] == pytest.approx((sec[0] - 1) ** 2)


def test_section_map_cut_follows_layout():
    _, sm = _map()
    lay = match.Layout((match.Region(3.0, 6.0), match.Region(14.0, 17.0)))
    c = sm.cut(lay)
    assert len(c.chorus_env) == len(c.type_idx) == lay.n
    ev = lay.eval_slices()
    assert np.all(c.type_idx[ev[0]] == 0) and np.all(c.type_idx[ev[1]] == 1)
    assert np.allclose(c.chorus_env[ev[1]], 1.0)


# ---------------------------------------------------------------- R5 path bit-identical (real plugins)

# sha256[:16] of the HEAD (77470cb) R5 chain on the signal below with the Eva R5 knobs, recorded before
# the r5b changes (scratch run 2026-11-28; two processes gave identical output). The plate return is not
# compared: Rev PLATE-140 differed in 1 of 3 runs of the same code (like PhoenixVerb, match_pool docstring).
R5_GOLDEN = {"front": "2ffa2b51c7d4eaf4", "tone": "3dbda85ab8603fa1", "ride": "c906ec9e7d97b440",
             "doubler": "8a168c6b898f8605", "delay": "c72ccdfae01484b3"}
EVA_R5_KNOBS = {"vocal_offset_lu": 1.5639467356085603, "ride_tolerance_lu": 2.0403975375218737,
                "comp_total_gr_db": 6.903910475352327, "brightness": 1.5, "deess_db": 3.0, "saturation": 1.5,
                "doubler_send_db": -14.268413752393952, "room_send_db": -12.071460206440182,
                "plate_send_db": -20.18452497766907, "plate_decay_s": 1.0990468167251242,
                "delay_send_db": -24.35151427444399, "fx_duck_db": 1.1346665005048115,
                "inst_duck_max_db": 0.8442407148221993, "glue_wet": 0.35, "hpf_hz": 120.0, "presence_hz": 3000.0,
                "presence_db": 0.0, "air_hz": 10000.0, "delay_type": 1, "inst_side_high_db": 0.6999303528574644,
                "par_comp_mix": 0.06839941396577807, "pre_level_strength": 0.3563279799716338}


def _golden_signal():
    rng = np.random.default_rng(7)
    t = np.arange(int(6 * SR)) / SR
    env = np.zeros_like(t)
    for a, b, g in ((0.3, 1.6, 1.0), (2.0, 3.1, 0.4), (3.5, 5.6, 0.8)):
        env += g * ((t > a) & (t < b)) * np.sin(np.pi * np.clip((t - a) / (b - a), 0, 1)) ** 0.3
    x = sum(np.sin(2 * np.pi * 220 * k * t) / k for k in range(1, 12)) * env * 0.1
    return (x + 0.002 * rng.standard_normal(len(t))).astype(np.float32)


def test_r5_chain_bit_identical_without_section_map():
    from mix_automation.config.plugin_registry import get_plugin_map

    keys = ("rx10_mouth_declick", "rx10_voice_denoise", "persistent_q", "vca_compressor", "uad_la2a",
            "uad_pultec_eqp1a", "rx10_deess", "saturation_knob", "vocal_doubler", "phoenix_verb", "rev_plate_140")
    pm = get_plugin_map()
    if not all(pm[k].loadable_path.exists() for k in keys) or not chain.KHS_LIMITER.loadable_path.exists():
        pytest.skip("plugins not installed")
    k = load_knobs(None, EVA_R5_KNOBS)
    x = _golden_signal()
    log = chain.StageLog()
    f, m = chain.lead_front(x, SR, log)
    tone = chain.lead_tone(f, m, SR, k, log)
    inst = np.stack([np.roll(x, 1000), np.roll(x, 3000)]) * 0.5
    ride, _ = chain.lead_ride(tone, inst, SR, k, log)
    s = chain.build_sends(ride, SR, k, 120.0, log)
    out = {"front": f, "tone": tone, "ride": ride, "doubler": s["doubler"], "delay": s["delay"]}
    got = {kk: hashlib.sha256(np.ascontiguousarray(v).tobytes()).hexdigest()[:16] for kk, v in out.items()}
    assert got == R5_GOLDEN
