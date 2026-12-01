"""Unit tests for v9.2 deterministic, guardrail-bounded vocal mixing (no VST3 required)."""

from __future__ import annotations

import numpy as np
import pytest
from scipy import signal

from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v8 import sections
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import (
    STAGE_ORDER,
    AblationFlags,
    V9Profile,
    V9Stage,
    load_v9_profile,
    validate_v9_profile,
)

SR = 44100


def _harmonic_voice(
    spans_levels: list[tuple[float, float, float]],
    dur_s: float,
    f0: float = 220.0,
    sr: int = SR,
    noise_floor: float = 1e-4,
) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(int(dur_s * sr)) / sr
    x = rng.standard_normal(len(t)) * noise_floor
    tone = sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.1) for k in range(1, 10))
    for a, b, g in spans_levels:
        m = (t >= a) & (t < b)
        ramp = np.sin(np.pi * np.clip((t[m] - a) / max(b - a, 1e-3), 0.0, 1.0)) ** 0.25
        x[m] += g * tone[m] * ramp
    return (0.12 * x).astype(np.float32)


def test_v9_default_profile_passes_guardrails():
    prof = validate_v9_profile(V9Profile())
    assert prof.inst_unmask_max_db <= 2.5
    assert prof.rcomp_release_ms >= 40.0
    assert prof.rcomp1_attack_ms < prof.rcomp_attack_ms  # fast peak-catch -> articulation-safe body
    assert prof.rcomp1_gr_db <= 4.5 and prof.rcomp2_gr_db <= 4.5
    assert prof.doubler_max_send_db <= -9.5
    assert prof.eq_punch_db == 0.0
    assert prof.vocal_target_offset_lu > 0.5
    assert prof.eq_body_restore_max_db > 0.0


def test_v9_guardrails_reject_runaway_values():
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"rcomp_release_ms": 12.0})
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"rcomp2_gr_db": 12.4})
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"inst_unmask_max_db": 3.0})
    with pytest.raises(ValueError, match="guardrail violation"):
        load_v9_profile(overrides={"cla76_mix_other": 0.12, "cla76_mix_chorus": 0.05})
    with pytest.raises(ValueError, match="unknown v9 profile"):
        load_v9_profile(overrides={"nonexistent_param": 1.0})


def test_ablation_stage_progression():
    flags = [AblationFlags.from_stage(s) for s in STAGE_ORDER]
    assert flags[0] == AblationFlags(False, False, False)
    assert flags[1] == AblationFlags(True, False, False)
    assert flags[2] == AblationFlags(True, True, False)
    assert flags[3] == AblationFlags(True, True, True)
    assert V9Stage("stage3_full") == V9Stage.STAGE3_FULL


def test_syllable_micro_level_evens_vowels_protects_consonants_and_silence():
    rng = np.random.default_rng(7)
    x = _harmonic_voice([(0.5, 1.5, 2.2), (2.0, 3.0, 0.45), (3.5, 4.5, 1.0)], 6.0, noise_floor=5e-4)
    sib_s, sib_e = int(1.92 * SR), int(2.00 * SR)
    sos = signal.butter(4, (5500.0, 10000.0), btype="bandpass", fs=SR, output="sos")
    sib = signal.sosfilt(sos, rng.standard_normal(sib_e - sib_s)) * 0.12
    x[sib_s:sib_e] += sib.astype(np.float32)

    y, stats = v9_dsp.syllable_micro_level(x, SR, strength=0.6, max_cut_db=4.5, max_boost_db=4.0)
    assert stats["after_p90_p10_db"] < stats["before_p90_p10_db"] - 2.0

    rms_loud_in = float(np.sqrt(np.mean(x[int(0.7 * SR) : int(1.3 * SR)] ** 2)))
    rms_quiet_in = float(np.sqrt(np.mean(x[int(2.2 * SR) : int(2.8 * SR)] ** 2)))
    rms_loud_out = float(np.sqrt(np.mean(y[int(0.7 * SR) : int(1.3 * SR)] ** 2)))
    rms_quiet_out = float(np.sqrt(np.mean(y[int(2.2 * SR) : int(2.8 * SR)] ** 2)))
    assert (rms_loud_out / rms_quiet_out) < (rms_loud_in / rms_quiet_in) * 0.72

    sib_in_rms = float(np.sqrt(np.mean(x[sib_s:sib_e] ** 2)))
    sib_out_rms = float(np.sqrt(np.mean(y[sib_s:sib_e] ** 2)))
    assert sib_out_rms <= sib_in_rms * 1.03

    sil_in = float(np.sqrt(np.mean(x[int(5.2 * SR) : int(5.9 * SR)] ** 2)))
    sil_out = float(np.sqrt(np.mean(y[int(5.2 * SR) : int(5.9 * SR)] ** 2)))
    assert abs(20.0 * np.log10((sil_out + 1e-12) / (sil_in + 1e-12))) < 0.25


def test_syllable_micro_level_section_local_preserves_chorus_over_verse():
    x = _harmonic_voice([(0.5, 5.5, 0.5), (6.5, 11.5, 1.8)], 12.0)
    spans = [(0.0, 6.0), (6.0, 12.0)]
    y_loc, st = v9_dsp.syllable_micro_level(x, SR, strength=0.6, section_spans=spans)
    assert st["mode"] == "section_local"
    v_in = float(np.sqrt(np.mean(x[1 * SR : 5 * SR] ** 2)))
    c_in = float(np.sqrt(np.mean(x[7 * SR : 11 * SR] ** 2)))
    v_out = float(np.sqrt(np.mean(y_loc[1 * SR : 5 * SR] ** 2)))
    c_out = float(np.sqrt(np.mean(y_loc[7 * SR : 11 * SR] ** 2)))
    assert abs(20.0 * np.log10(c_out / v_out) - 20.0 * np.log10(c_in / v_in)) < 0.8


def test_section_drive_never_inverts_verse_above_chorus():
    lead = _harmonic_voice([(0.5, 9.5, 0.6), (10.5, 19.5, 1.6), (20.5, 29.5, 0.6)], 30.0)
    spans = [
        (0.0, 10.0, "01_Verse_PreChorus"),
        (10.0, 20.0, "02_Chorus"),
        (20.0, 30.0, "03_Verse_PreChorus"),
    ]
    smap = sections.build_section_map_from_spans(lead, SR, 120.0, spans)

    rng = np.random.default_rng(1)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.04
    inst[:, 10 * SR : 20 * SR] *= 2.0

    pre, post, rows = v9_dsp.section_drive_envelope(lead, inst, smap, SR, tempo_bpm=120.0)
    assert len(rows) == 3
    assert rows[1]["pre_trim_db"] > rows[0]["pre_trim_db"] + 1.5
    assert float(pre[15 * SR]) > float(pre[5 * SR]) + 1.5
    assert abs(float(post[15 * SR])) <= 1.0 + 1e-6


def test_balance_sections_to_backing_fixes_chorus_burial_and_verse_float():
    lead = _harmonic_voice([(0.5, 9.5, 1.0), (10.5, 19.5, 1.0), (20.5, 29.5, 1.0)], 30.0)
    spans = [
        (0.0, 10.0, "01_Verse_PreChorus"),
        (10.0, 20.0, "02_Chorus"),
        (20.0, 30.0, "03_Verse_PreChorus"),
    ]
    smap = sections.build_section_map_from_spans(lead, SR, 120.0, spans)
    rng = np.random.default_rng(5)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.04
    inst[:, 10 * SR : 20 * SR] *= 10.0 ** (5.0 / 20.0)

    out, rows = v9_dsp.balance_sections_to_backing(
        lead, inst, smap, SR, tempo_bpm=120.0, follow=0.9, chorus_lift_lu=0.5, max_adjust_db=3.0
    )
    assert rows[1]["adjust_db"] > 1.5 and rows[0]["adjust_db"] < -0.5

    kv = v8_dsp.k_weight(np.stack([out, out]), SR)
    ki = v8_dsp.k_weight(inst, SR)
    v_vi = v8_dsp.lufs_ungated(float(np.sum(np.mean(kv[:, 2 * SR : 8 * SR] ** 2, axis=1)))) - (
        v8_dsp.lufs_ungated(float(np.sum(np.mean(ki[:, 2 * SR : 8 * SR] ** 2, axis=1))))
    )
    c_vi = v8_dsp.lufs_ungated(float(np.sum(np.mean(kv[:, 12 * SR : 18 * SR] ** 2, axis=1)))) - (
        v8_dsp.lufs_ungated(float(np.sum(np.mean(ki[:, 12 * SR : 18 * SR] ** 2, axis=1))))
    )
    assert c_vi > v_vi - 0.5


def test_backing_guided_eq_finds_resonances_preserves_body_and_validates():
    rng = np.random.default_rng(99)
    t = np.arange(8 * SR) / SR
    base = sum(np.sin(2.0 * np.pi * 220.0 * k * t) / (k**1.2) for k in range(1, 25))
    voice = (
        0.08 * base
        + 0.09 * np.sin(2.0 * np.pi * 3200.0 * t)
        + 0.04 * np.sin(2.0 * np.pi * 9200.0 * t)
        + 0.005 * rng.standard_normal(len(t))
    ).astype(np.float32)
    sos_dark = signal.butter(2, 2500.0, btype="lowpass", fs=SR, output="sos")
    inst = signal.sosfilt(sos_dark, rng.standard_normal((2, len(t))) * 0.05).astype(np.float32)

    cfg = v9_dsp.backing_guided_eq_profile(voice, inst, SR)
    validated = ceq.validate(cfg)
    assert validated["format"] == ceq.FORMAT

    bands = validated["bands"]
    assert bands[0]["type"] == "Highpass"
    assert 80.0 <= bands[0]["frequency_hz"] <= 105.0
    freqs = [b["frequency_hz"] for b in bands if b["type"] == "Peaking" and b["gain_db"] < 0]
    assert any(abs(np.log2(f / 3200.0)) < 0.15 for f in freqs)
    assert any(abs(np.log2(f / 9200.0)) < 0.10 for f in freqs)

    # Thin high-register chorus voice must trigger core_body_restore (never hollow out!)
    thin_voice = (
        0.10 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.05 * np.sin(2.0 * np.pi * 2000.0 * t)
        + 0.004 * rng.standard_normal(len(t))
    ).astype(np.float32)
    cfg_thin = v9_dsp.backing_guided_eq_profile(thin_voice, inst, SR, section_tag="chorus")
    tags = [p["tag"] for p in cfg_thin["source"]["peaks"]]
    assert "core_body_restore" in tags
    assert cfg_thin["source"]["body_restore_db"] > 0.5


def test_classify_section_roles_separates_verse_prechorus_and_chorus():
    lead = _harmonic_voice(
        [(0.5, 9.5, 0.5), (10.5, 19.5, 0.8), (20.5, 29.5, 1.5), (30.5, 39.5, 0.4)], 40.0
    )
    spans = [
        (0.0, 10.0, "01_Verse_PreChorus"),
        (10.0, 20.0, "02_Verse_PreChorus"),
        (20.0, 30.0, "03_Chorus"),
        (30.0, 40.0, "04_Quiet_Bridge_Verse"),
    ]
    smap = sections.build_section_map_from_spans(lead, SR, 120.0, spans)
    rng = np.random.default_rng(7)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.04
    inst[:, 10 * SR : 20 * SR] *= 1.4
    inst[:, 20 * SR : 30 * SR] *= 2.0

    rows, envs = v9_dsp.classify_section_roles(lead, inst, smap, SR, tempo_bpm=120.0)
    assert [r["mix_role"] for r in rows] == ["verse", "prechorus", "chorus", "verse"]
    wsum = envs["verse"] + envs["prechorus"] + envs["chorus"]
    assert np.allclose(wsum, 1.0, atol=1e-4)
    # Pre-comp trim should normalize quiet sections up and loud chorus down toward -18 dBFS
    assert rows[3]["pre_trim_db"] > rows[2]["pre_trim_db"] + 3.0


def test_reversible_punch_eq_only_lifts_target_midband():
    t = np.arange(2 * SR) / SR
    sig = (
        np.sin(2.0 * np.pi * 250.0 * t)
        + np.sin(2.0 * np.pi * 1800.0 * t)
        + np.sin(2.0 * np.pi * 10000.0 * t)
    ).astype(np.float32)
    y0 = v9_dsp.apply_punch_peaking_eq(sig, SR, gain_db=0.0)
    assert np.allclose(y0, sig)
    y1 = v9_dsp.apply_punch_peaking_eq(sig, SR, gain_db=1.5, freq_hz=1800.0, q=1.0)
    freqs = np.fft.rfftfreq(len(sig), 1.0 / SR)
    s_in = np.abs(np.fft.rfft(sig))
    s_out = np.abs(np.fft.rfft(y1))
    i1 = int(np.argmin(np.abs(freqs - 1800.0)))
    i2 = int(np.argmin(np.abs(freqs - 10000.0)))
    d_1k8 = 20.0 * np.log10(s_out[i1] / s_in[i1])
    d_10k = 20.0 * np.log10(s_out[i2] / s_in[i2])
    assert 1.2 <= d_1k8 <= 1.7 and abs(d_10k) < 0.25


def test_adaptive_mid_unmask_preserves_side_and_caps_mid_cut():
    rng = np.random.default_rng(11)
    n = 4 * SR
    t = np.arange(n) / SR
    mid_in = rng.standard_normal(n) * 0.08
    side_in = rng.standard_normal(n) * 0.06
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)

    vocal = np.zeros(n, dtype=np.float32)
    m = (t >= 1.0) & (t < 3.0)
    vocal[m] = (0.15 * np.sin(2.0 * np.pi * 1800.0 * t[m])).astype(np.float32)

    out, stats = v9_dsp.adaptive_mid_unmask(inst, vocal, SR, max_db=5.0)
    assert stats["max_db"] == pytest.approx(2.5)

    side_out = 0.5 * (out[0] - out[1])
    side_err_db = 10.0 * np.log10(
        (np.sum((side_out - side_in) ** 2) + 1e-20) / (np.sum(side_in**2) + 1e-20)
    )
    assert side_err_db < -90.0

    mid_out = 0.5 * (out[0] + out[1])
    sos = signal.butter(4, (1200.0, 2800.0), btype="bandpass", fs=SR, output="sos")
    m_in_bp = signal.sosfilt(sos, mid_in)
    m_out_bp = signal.sosfilt(sos, mid_out)
    sing_diff_db = 10.0 * np.log10(
        np.mean(m_out_bp[int(1.3 * SR) : int(2.7 * SR)] ** 2)
        / np.mean(m_in_bp[int(1.3 * SR) : int(2.7 * SR)] ** 2)
    )
    sil_diff_db = 10.0 * np.log10(
        np.mean(m_out_bp[int(0.2 * SR) : int(0.8 * SR)] ** 2)
        / np.mean(m_in_bp[int(0.2 * SR) : int(0.8 * SR)] ** 2)
    )
    assert -2.8 <= sing_diff_db <= -0.8
    assert abs(sil_diff_db) < 0.15


def test_adaptive_mid_unmask_ducks_less_in_verse_than_chorus():
    rng = np.random.default_rng(19)
    n = 6 * SR
    t = np.arange(n) / SR
    mid_in = rng.standard_normal(n) * 0.08
    side_in = rng.standard_normal(n) * 0.05
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)
    vocal = (0.15 * np.sin(2.0 * np.pi * 1800.0 * t)).astype(np.float32)
    chorus_env = np.zeros(n, dtype=np.float32)
    chorus_env[3 * SR :] = 1.0

    out, stats = v9_dsp.adaptive_mid_unmask(
        inst, vocal, SR, max_db=0.9, chorus_env=chorus_env, verse_scale=0.4
    )
    assert stats["verse_scale"] == pytest.approx(0.4)
    sos = signal.butter(4, (1200.0, 2800.0), btype="bandpass", fs=SR, output="sos")
    m_in = signal.sosfilt(sos, mid_in)
    m_out = signal.sosfilt(sos, 0.5 * (out[0] + out[1]))
    gr_verse = -10.0 * np.log10(
        np.mean(m_out[int(0.5 * SR) : int(2.5 * SR)] ** 2)
        / np.mean(m_in[int(0.5 * SR) : int(2.5 * SR)] ** 2)
    )
    gr_chorus = -10.0 * np.log10(
        np.mean(m_out[int(3.5 * SR) : int(5.5 * SR)] ** 2)
        / np.mean(m_in[int(3.5 * SR) : int(5.5 * SR)] ** 2)
    )
    assert gr_chorus > gr_verse + 0.25


def test_backing_space_distinguishes_sparse_ballad_from_dense_rock():
    rng = np.random.default_rng(3)
    n = 6 * SR
    t = np.arange(n) / SR

    pad = 0.05 * np.sin(2.0 * np.pi * 260.0 * t)
    ballad = np.stack([pad, pad * 0.95]).astype(np.float32)

    rock = rng.standard_normal((2, n)).astype(np.float32) * 0.03
    pulse = np.zeros(n)
    for k in range(36):
        i0 = int(k * SR / 6)
        i1 = min(n, i0 + int(0.03 * SR))
        pulse[i0:i1] = 1.0
    rock = (rock * (0.2 + 2.5 * pulse)).astype(np.float32)

    plan_b = v9_dsp.analyze_backing_space(ballad, SR, tempo_bpm=78.0)
    plan_r = v9_dsp.analyze_backing_space(rock, SR, tempo_bpm=155.0)

    assert plan_b.density_01 < plan_r.density_01
    assert plan_b.plate_decay_s > plan_r.plate_decay_s
    assert plan_b.plate_send_db > plan_r.plate_send_db
    assert plan_b.fx_duck_db < plan_r.fx_duck_db
    max_doubler = V9Profile().doubler_max_send_db + 1e-6
    assert plan_r.doubler_send_db + plan_r.doubler_chorus_extra_db <= max_doubler


def test_section_space_automation_ducks_verse_opens_chorus():
    n = 4 * SR
    wet = np.ones((2, n), dtype=np.float32) * 0.5
    chorus_env = np.zeros(n, dtype=np.float32)
    chorus_env[2 * SR :] = 1.0
    out = v9_dsp.apply_section_space_automation(wet, chorus_env, verse_attenuation_db=4.0)
    assert out[0, 3 * SR] == pytest.approx(0.5, rel=1e-5)
    assert out[0, 1 * SR] == pytest.approx(0.5 * 10.0 ** (-4.0 / 20.0), rel=1e-5)


def test_midrange_bandpass_blocks_hf_sizzle():
    t = np.arange(2 * SR) / SR
    sig = (np.sin(2.0 * np.pi * 1000.0 * t) + np.sin(2.0 * np.pi * 10000.0 * t)).astype(np.float32)
    bp = v9_dsp.midrange_bandpass(sig, SR, 240.0, 4000.0)
    freqs = np.fft.rfftfreq(len(bp), 1.0 / SR)
    spec = np.abs(np.fft.rfft(bp))
    e_1k = spec[np.argmin(np.abs(freqs - 1000.0))]
    e_10k = spec[np.argmin(np.abs(freqs - 10000.0))]
    assert 20.0 * np.log10((e_10k + 1e-12) / (e_1k + 1e-12)) < -20.0


def test_v9_plugin_rack_presets_auto_selection_and_overrides():
    from mix_automation.config.plugin_registry import get_plugin_map
    from mix_automation.io.song_builder import DEFAULT_S1_PLUGIN_SPECS
    from mix_automation.v9.plugin_slots import (
        ROLE_CHOICES,
        V9_RACK_PRESETS,
        parse_role_overrides,
        registry_key_for,
        resolve_v9_plugin_rack,
        s1_spec_key_for,
    )

    pmap = get_plugin_map()
    for role, choices in ROLE_CHOICES.items():
        for key in choices:
            if key in ("none", "dsp_delay"):
                continue
            assert key in pmap, f"{role}: {key} missing from plugin_registry"
            s1_k = s1_spec_key_for(key)
            assert s1_k in DEFAULT_S1_PLUGIN_SPECS, f"{role}: {s1_k} missing from S1 specs"
            assert registry_key_for(s1_k) == key

    for name in V9_RACK_PRESETS:
        rack, resolved = resolve_v9_plugin_rack(name)
        assert resolved == name
        assert rack.sculpt_eq == "persistent_q"

    rack_b, nm_b = resolve_v9_plugin_rack("auto", archetype="lush_ballad")
    assert nm_b == "ballad_silky" and rack_b.main_reverb == "exponential_r2"
    rack_r, nm_r = resolve_v9_plugin_rack("auto", archetype="dry_tight")
    assert nm_r == "rock_punch" and rack_r.body_comp == "waves_cla3a"

    ov = parse_role_overrides(["level_comp1=waves_c1", "main_reverb=exponential_r2"])
    rack_ov, _ = resolve_v9_plugin_rack("ryo_default", overrides=ov)
    assert rack_ov.level_comp1 == "waves_c1" and rack_ov.main_reverb == "exponential_r2"

    rack_fast, _ = resolve_v9_plugin_rack("ryo_default", fast_comp=True)
    assert not rack_fast.level_comp1.startswith("waves_")
    assert rack_fast.delay == "khs_dual_delay"

    with pytest.raises(ValueError, match="invalid v9 plugin"):
        resolve_v9_plugin_rack("ryo_default", overrides={"body_comp": "nonexistent_plug"})
    with pytest.raises(ValueError, match="unknown v9 plugin role"):
        parse_role_overrides(["bad_role=waves_rcomp"])


def test_v9_live_song_export_builds_full_vst3_inserts_fx_buses_and_split_clips(tmp_path):
    import json

    import soundfile as sf

    from mix_automation.io.song_builder import DEFAULT_S1_PLUGIN_SPECS, create_vstpreset_bytes
    from mix_automation.v8 import s1_preset as sp
    from mix_automation.v9 import chain as v9_chain
    from mix_automation.v9.plugin_slots import PresetCollector, V9PluginRack, s1_spec_key_for
    from mix_automation.v9.s1_export import check_song_v9, export_v9_song

    v9_dir = tmp_path / "demo_v9"
    stems = v9_dir / "stems"
    stems.mkdir(parents=True)
    n = SR * 8
    stereo = np.zeros((2, n), dtype=np.float32)
    stereo[0, :SR] = 0.05
    stereo[1, :SR] = 0.05
    for fname in ("lead_pre_chain.wav", "lead_dry.wav", "lead_raw_backup.wav", "inst_unmasked.wav", "inst_work.wav"):
        sf.write(str(stems / fname), stereo.T, SR, subtype="FLOAT")

    collector = PresetCollector()

    def _add(ch: str, role: str, reg_key: str, meta: dict | None = None) -> None:
        s1_k = s1_spec_key_for(reg_key)
        blob = create_vstpreset_bytes(DEFAULT_S1_PLUGIN_SPECS[s1_k].class_id, f"STATE_{role}".encode())
        collector.capture_bytes(ch, role, reg_key, blob, meta=meta)

    _add(v9_chain.CH_LEAD, "sculpt_eq", "persistent_q")
    _add(v9_chain.CH_LEAD, "level_comp1", "waves_rcomp_mono")
    _add(v9_chain.CH_LEAD, "level_comp2", "waves_c1_mono")
    _add(v9_chain.CH_LEAD, "body_comp", "uad_la2a")
    _add(v9_chain.CH_LEAD, "color_eq", "slick_eq")
    _add(v9_chain.CH_LEAD, "deesser", "rx10_deess")
    _add(v9_chain.CH_LEAD, "lead_limiter", "khs_limiter")
    _add(v9_chain.CH_LEAD, "user_polish_eq", "persistent_q")

    _add(v9_chain.CH_FX_PAR_COMP, "parallel_comp", "waves_cla76", {"live_send_db": -16.5})
    _add(v9_chain.CH_FX_MID_SAT, "mid_sat_bandpass", "persistent_q")
    _add(v9_chain.CH_FX_MID_SAT, "mid_saturator", "saturation_knob", {"live_send_db": -17.0})
    _add(v9_chain.CH_FX_DOUBLER, "doubler", "vocal_doubler")
    _add(v9_chain.CH_FX_DOUBLER, "doubler_post_eq", "persistent_q")
    _add(v9_chain.CH_FX_ROOM, "room_reverb", "phoenix_verb")
    _add(v9_chain.CH_FX_ROOM, "room_post_eq", "persistent_q")
    _add(v9_chain.CH_FX_PLATE, "main_reverb", "rev_plate_140")
    _add(v9_chain.CH_FX_PLATE, "plate_post_eq", "persistent_q")
    _add(v9_chain.CH_FX_DELAY, "delay", "khs_dual_delay")
    _add(v9_chain.CH_FX_DELAY, "delay_post_eq", "persistent_q")

    _add(v9_chain.CH_MASTER, "master_saturator", "saturation_knob")
    _add(v9_chain.CH_MASTER, "master_glue", "vca_compressor")
    _add(v9_chain.CH_MASTER, "master_limiter", "wave_breaker")

    collector.save_to_dir(v9_dir / "s1_presets")

    rep = {
        "song": "DemoSong",
        "sr": SR,
        "tempo_bpm": 120.0,
        "plugin_rack": V9PluginRack(level_comp2="waves_c1", color_eq="slick_eq").to_dict(),
        "balance": {"applied_gain_db": -3.2},
        "space_plan": {
            "doubler_send_db": -17.2,
            "room_send_db": -15.0,
            "plate_send_db": -18.5,
            "delay_send_db": -22.5,
        },
        "sections": {
            "table": [
                {"label": "01_Verse", "type": "verse", "t0": 0.0, "t1": 4.0},
                {"label": "02_Chorus", "type": "chorus", "t0": 4.0, "t1": 8.0},
            ],
            "balance": [
                {"label": "01_Verse", "adjust_db": -0.6},
                {"label": "02_Chorus", "adjust_db": +0.8},
            ],
        },
        "stages": [{"stage": "mix_work_gain", "gain_db": 2.4}],
    }
    (v9_dir / "mix_report.json").write_text(json.dumps(rep), encoding="utf-8")

    exp = export_v9_song(v9_dir, mode="live", load_presets_check=False)
    assert exp["mode"] == "live"
    assert exp["check_issues"] == []
    assert exp["section_clip_events"] == 2
    assert len(exp["lead_inserts"]) == 8
    assert len(exp["fx_channels"]) == 6
    assert len(exp["lead_sends"]) == 6
    assert len(exp["master_inserts"]) == 3
    assert check_song_v9(exp["song"], load_presets=False) == []

    members = sp.read_song_members(exp["song"])
    mixer = sp.parse_s1_xml(members["Devices/audiomixer.xml"])
    ins = sp.channel_inserts(mixer)
    assert len(ins[v9_chain.CH_LEAD]) == 8
    assert len(ins[v9_chain.CH_FX_PAR_COMP]) == 1
    assert len(ins[v9_chain.CH_FX_MID_SAT]) == 2
    assert len(ins[v9_chain.CH_FX_DELAY]) == 2
    assert len(ins[v9_chain.CH_MASTER]) == 3
    assert any(ch.tag == "AudioGroupChannel" and ch.get("label") == "Vocal Bus" for ch in mixer.iter())
    assert sum(1 for ch in mixer.iter("AudioEffectChannel")) == 6
    # Verify Vocal Lead is a true 1-channel Mono track feeding Stereo Vocal Bus
    lead_ch = next(
        ch for ch in mixer.iter("AudioTrackChannel") if ch.get("label") == v9_chain.CH_LEAD
    )
    spk = next(e for e in lead_ch if e.get(sp.XID) == "speakerType")
    assert spk.get("type") == "Mono"
    assert sf.info(exp["tracks"][v9_chain.CH_LEAD]).channels == 1
    from mix_automation.v9.config import V9_VERSION_TAG

    assert f"{V9_VERSION_TAG}_live_mono.song" in exp["song"]


def test_v9_live_3sec_song_export_builds_verse_prechorus_chorus_tracks(tmp_path):
    import json

    import soundfile as sf

    from mix_automation.io.song_builder import DEFAULT_S1_PLUGIN_SPECS, create_vstpreset_bytes
    from mix_automation.v8 import s1_preset as sp
    from mix_automation.v9 import chain as v9_chain
    from mix_automation.v9.config import V9_VERSION_TAG
    from mix_automation.v9.plugin_slots import PresetCollector, V9PluginRack, s1_spec_key_for
    from mix_automation.v9.s1_export import check_song_v9, export_v9_song

    v9_dir = tmp_path / "demo_v95"
    stems = v9_dir / "stems"
    stems.mkdir(parents=True)
    n = SR * 12
    stereo = np.zeros((2, n), dtype=np.float32)
    stereo[0, :SR] = 0.05
    stereo[1, :SR] = 0.05
    for fname in ("lead_pre_chain.wav", "lead_dry.wav", "lead_raw_backup.wav", "inst_unmasked.wav", "inst_work.wav"):
        sf.write(str(stems / fname), stereo.T, SR, subtype="FLOAT")

    collector = PresetCollector()

    def _add(ch: str, role: str, reg_key: str, meta: dict | None = None) -> None:
        s1_k = s1_spec_key_for(reg_key)
        blob = create_vstpreset_bytes(DEFAULT_S1_PLUGIN_SPECS[s1_k].class_id, f"STATE_{role}".encode())
        collector.capture_bytes(ch, role, reg_key, blob, meta=meta)

    for rname in ("verse", "prechorus", "chorus"):
        ch = v9_chain.ROLE_CHANNEL_NAMES[rname]
        _add(ch, "sculpt_eq", "persistent_q")
        _add(ch, "level_comp1", "waves_rcomp_mono")
        _add(ch, "level_comp2", "waves_rcomp_mono")
        _add(ch, "body_comp", "uad_la2a")
        _add(ch, "color_eq", "slick_eq")
        _add(ch, "deesser", "rx10_deess")
        _add(ch, "lead_limiter", "khs_limiter")
        _add(ch, "user_polish_eq", "persistent_q")

    _add(
        v9_chain.CH_FX_PAR_COMP,
        "parallel_comp",
        "waves_cla76",
        {"live_send_db": -11.5, "role_sends_db": {"verse": -6.7, "prechorus": -2.7, "chorus": 0.0}},
    )
    _add(
        v9_chain.CH_FX_DOUBLER,
        "doubler",
        "vocal_doubler",
        {"role_sends_db": {"verse": -20.0, "prechorus": -15.5, "chorus": -12.5}},
    )
    _add(v9_chain.CH_FX_DOUBLER, "doubler_post_eq", "persistent_q")
    _add(
        v9_chain.CH_FX_PLATE,
        "main_reverb",
        "exponential_r2",
        {"role_sends_db": {"verse": -20.0, "prechorus": -18.0, "chorus": -16.0}},
    )
    _add(v9_chain.CH_FX_PLATE, "plate_post_eq", "persistent_q")
    _add(v9_chain.CH_MASTER, "master_saturator", "saturation_knob")
    _add(v9_chain.CH_MASTER, "master_glue", "vca_compressor")
    _add(v9_chain.CH_MASTER, "master_limiter", "wave_breaker")
    collector.save_to_dir(v9_dir / "s1_presets")

    rep = {
        "song": "Demo3Sec",
        "sr": SR,
        "tempo_bpm": 120.0,
        "plugin_rack": V9PluginRack().to_dict(),
        "balance": {"applied_gain_db": -1.5},
        "space_plan": {"doubler_send_db": -13.5, "room_send_db": -15.5, "plate_send_db": -16.0, "delay_send_db": -21.0},
        "sections": {
            "active_roles": ["verse", "prechorus", "chorus"],
            "role_faders_db": {"verse": -0.5, "prechorus": 0.0, "chorus": 0.8},
            "drive": [
                {"label": "01_A", "mix_role": "verse", "t0": 0.0, "t1": 4.0, "pre_trim_db": 2.5},
                {"label": "02_B", "mix_role": "prechorus", "t0": 4.0, "t1": 8.0, "pre_trim_db": 0.5},
                {"label": "03_C", "mix_role": "chorus", "t0": 8.0, "t1": 12.0, "pre_trim_db": -1.2},
            ],
        },
        "stages": [{"stage": "mix_work_gain", "gain_db": 1.8}],
    }
    (v9_dir / "mix_report.json").write_text(json.dumps(rep), encoding="utf-8")

    exp = export_v9_song(v9_dir, mode="live", load_presets_check=False)
    assert exp["mode"] == "live_3sec"
    assert exp["check_issues"] == []
    assert f"{V9_VERSION_TAG}_live_3sec_mono.song" in exp["song"]
    assert check_song_v9(exp["song"], load_presets=False) == []
    assert set(exp["lead_tracks"]) == {
        v9_chain.CH_LEAD_VERSE,
        v9_chain.CH_LEAD_PRECHORUS,
        v9_chain.CH_LEAD_CHORUS,
    }
    members = sp.read_song_members(exp["song"])
    mixer = sp.parse_s1_xml(members["Devices/audiomixer.xml"])
    ins = sp.channel_inserts(mixer)
    for rname in ("verse", "prechorus", "chorus"):
        ch_lbl = v9_chain.ROLE_CHANNEL_NAMES[rname]
        assert len(ins[ch_lbl]) == 8
        ch = next(c for c in mixer.iter("AudioTrackChannel") if c.get("label") == ch_lbl)
        spk = next(e for e in ch if e.get(sp.XID) == "speakerType")
        assert spk.get("type") == "Mono"
    # Verify section-differentiated sends: Chorus drives Parallel Comp at 0 dB, Verse/Pre lower!
    chorus_sends = {s["dest"]: s["level_db"] for s in exp["lead_sends"][v9_chain.CH_LEAD_CHORUS]}
    verse_sends = {s["dest"]: s["level_db"] for s in exp["lead_sends"][v9_chain.CH_LEAD_VERSE]}
    assert chorus_sends[v9_chain.CH_FX_PAR_COMP] == pytest.approx(0.0)
    assert verse_sends[v9_chain.CH_FX_PAR_COMP] == pytest.approx(-6.7)
    assert chorus_sends[v9_chain.CH_FX_DOUBLER] > verse_sends[v9_chain.CH_FX_DOUBLER] + 5.0
    assert chorus_sends[v9_chain.CH_FX_PLATE] > verse_sends[v9_chain.CH_FX_PLATE] + 3.0
    assert exp["fx_faders_db"][v9_chain.CH_FX_PAR_COMP] == pytest.approx(-11.5)


def test_s1_automation_envelopex_roundtrip_and_native_sc_fxpreset():
    from mix_automation.v8 import s1_preset as sp
    from mix_automation.v9 import s1_automation as sa

    assert sa.db_to_envelopex_value(0.0) == pytest.approx(10.0 ** (-10.0 / 20.0), rel=1e-7)
    assert sa.db_to_envelopex_value(10.0) == pytest.approx(1.0, rel=1e-7)
    pts = [(0.0, 0.0), (1.5, -2.4), (3.25, 1.85), (8.0, 0.0)]
    blob = sa.encode_envelopex(pts)
    dec = sa.decode_envelopex(blob)
    assert len(dec) == len(pts)
    for (b0, g0), (b1, g1) in zip(pts, dec, strict=True):
        assert b1 == pytest.approx(b0, abs=1e-9)
        assert g1 == pytest.approx(g0, abs=1e-6)

    fx = sa.render_s1_native_compressor_fxpreset(threshold_db=-26.0, ratio=8.0, attack_ms=6.0, release_ms=140.0)
    sp.check_class(fx, sa.S1_NATIVE_COMP_CID)
    xml_slot = sa.render_s1_native_sc_comp_slot_xml(
        3, "{11111111-1111-1111-1111-111111111111}", "{22222222-2222-2222-2222-222222222222}",
        "Presets/Channels/FX Plate/3 - Compressor.fxpreset",
    )
    assert 'sideChainActive="1"' in xml_slot and 'name="FX03"' in xml_slot


def test_phrase_distance_automation_lifts_momentary_dips_and_protects_silence():
    rng = np.random.default_rng(101)
    # 12s track: steady vocal with a 2s momentary dip (4.5-6.5s) and silence (10.5-12s)
    lead = _harmonic_voice([(0.5, 4.4, 1.2), (4.5, 6.5, 0.48), (6.6, 10.2, 1.2)], 12.0, noise_floor=2e-4)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.05
    role_rows = [{"label": "01_Chorus", "mix_role": "chorus", "t0": 0.0, "t1": 12.0}]
    out, role_pts, stats = v9_dsp.compute_phrase_distance_automation(
        lead, inst, role_rows, {"chorus": 0.8}, SR, strength=0.70, max_boost_db=3.0, max_cut_db=2.5
    )
    assert stats["enabled"] is True
    assert stats["after_eff_vi_p10_db"] > stats["before_eff_vi_p10_db"] + 0.4
    assert stats["after_eff_vi_p90_p10_db"] < stats["before_eff_vi_p90_p10_db"] - 0.5
    assert len(role_pts["chorus"]) >= 4
    # Silence tail must remain untouched (< 0.25 dB change)
    sil_in = float(np.sqrt(np.mean(lead[int(11.0 * SR) : int(11.8 * SR)] ** 2)))
    sil_out = float(np.sqrt(np.mean(out[int(11.0 * SR) : int(11.8 * SR)] ** 2)))
    assert abs(20.0 * np.log10((sil_out + 1e-12) / (sil_in + 1e-12))) < 0.25


def test_backing_guided_eq_clears_nasal_muffle_and_pushes_forward_clarity():
    rng = np.random.default_rng(77)
    t = np.arange(6 * SR) / SR
    # Heavily nasal/muffled vocal (strong 950 Hz, weak 2-6 kHz)
    muffled = (
        0.16 * np.sin(2.0 * np.pi * 950.0 * t)
        + 0.08 * np.sin(2.0 * np.pi * 480.0 * t)
        + 0.02 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.008 * np.sin(2.0 * np.pi * 4500.0 * t)
        + 0.002 * rng.standard_normal(len(t))
    ).astype(np.float32)
    inst = rng.standard_normal((2, len(t))).astype(np.float32) * 0.04
    cfg = v9_dsp.backing_guided_eq_profile(muffled, inst, SR, section_tag="chorus")
    tags = {p["tag"] for p in cfg["source"]["peaks"]}
    assert "nasal_muffle_clear" in tags
    assert "forward_core_push" in tags
    assert "contour_clarity_restore" in tags
    assert cfg["source"]["nasal_cut_db"] < -0.4
    assert cfg["source"]["forward_push_db"] > 0.5
    assert cfg["source"]["clarity_restore_db"] > 0.5


def test_v9_live_export_wires_native_sidechain_envelopex_and_vocal_bus_glue(tmp_path):
    import json
    import zipfile

    import soundfile as sf

    from mix_automation.io.song_builder import create_vstpreset_bytes, load_s1_plugin_specs
    from mix_automation.v8 import s1_preset as sp
    from mix_automation.v9 import chain as v9_chain
    from mix_automation.v9 import s1_automation as sa
    from mix_automation.v9.config import V9_VERSION_TAG
    from mix_automation.v9.plugin_slots import PresetCollector, V9PluginRack, s1_spec_key_for
    from mix_automation.v9.s1_export import check_song_v9, export_v9_song

    v9_dir = tmp_path / "demo_v9_sc"
    stems = v9_dir / "stems"
    stems.mkdir(parents=True)
    n = SR * 4
    sf.write(str(stems / "lead_pre_chain.wav"), np.zeros(n, dtype=np.float32), SR, subtype="FLOAT")
    sf.write(str(stems / "inst_unmasked.wav"), np.zeros((n, 2), dtype=np.float32), SR, subtype="FLOAT")

    specs = load_s1_plugin_specs()
    collector = PresetCollector()

    def _add(ch: str, role: str, reg_key: str, meta: dict | None = None) -> None:
        cid = specs[s1_spec_key_for(reg_key)].class_id
        collector.capture_bytes(ch, role, reg_key, create_vstpreset_bytes(cid, b"COMP", b""), meta=meta)

    for ch in (v9_chain.CH_LEAD_VERSE, v9_chain.CH_LEAD_CHORUS):
        _add(ch, "sculpt_eq", "persistent_q")
        _add(ch, "resonance_tamer", "soothe2")
    _add(v9_chain.CH_VOCAL_BUS, "vocal_bus_glue", "vca_compressor")
    _add(
        v9_chain.CH_FX_PLATE,
        "main_reverb",
        "exponential_r2",
        {
            "role_sends_db": {"verse": -20.0, "chorus": -15.0},
            "sc_duck": {"threshold_db": -26.0, "ratio": 8.0, "attack_ms": 6.0, "release_ms": 140.0},
        },
    )
    _add(v9_chain.CH_MASTER, "master_limiter", "wave_breaker")
    collector.save_to_dir(v9_dir / "s1_presets")

    auto_json = {
        "format": "v9_phrase_automation/1",
        "tempo_bpm": 120.0,
        "role_faders_db": {"verse": -1.0, "chorus": 1.2},
        "role_breakpoints_s_db": {
            "verse": [[0.0, -1.0], [1.0, -0.2], [2.0, -1.0]],
            "chorus": [[0.0, 1.2], [2.5, 2.4], [4.0, 1.2]],
        },
    }
    (v9_dir / "v9_phrase_automation.json").write_text(json.dumps(auto_json), encoding="utf-8")

    rep = {
        "song": "DemoSCAuto",
        "sr": SR,
        "tempo_bpm": 120.0,
        "plugin_rack": V9PluginRack().to_dict(),
        "balance": {"applied_gain_db": -1.0},
        "space_plan": {"plate_send_db": -15.0},
        "sections": {
            "active_roles": ["verse", "chorus"],
            "role_faders_db": {"verse": -1.0, "chorus": 1.2},
            "drive": [
                {"label": "01_A", "mix_role": "verse", "t0": 0.0, "t1": 2.0, "pre_trim_db": 1.0},
                {"label": "02_C", "mix_role": "chorus", "t0": 2.0, "t1": 4.0, "pre_trim_db": -0.5},
            ],
        },
        "stages": [{"stage": "mix_work_gain", "gain_db": 1.2}],
    }
    (v9_dir / "mix_report.json").write_text(json.dumps(rep), encoding="utf-8")

    exp = export_v9_song(v9_dir, mode="live", load_presets_check=False)
    assert exp["check_issues"] == []
    assert check_song_v9(exp["song"], load_presets=False) == []
    assert f"{V9_VERSION_TAG}_live_3sec_sc_auto.song" in exp["song"]
    assert exp["vocal_bus_inserts"] == ["VCA Compressor"]
    assert "FX Plate" in exp["sidechain_ducking"]

    with zipfile.ZipFile(exp["song"]) as z:
        am = z.read("Devices/audiomixer.xml").decode("utf-8")
        assert am.count('sideChainActive="1"') == 1
        assert am.count("/AudioInput01") == 2  # Lead A + Lead C both duck FX Plate
        assert am.count('x:id="Automation" mode="1"') == 2
        pts_c = sa.decode_envelopex(z.read("Envelopes/Lead_C_Chorus/ボリューム.envelopex"))
        assert len(pts_c) == 3
        assert pts_c[1][1] == pytest.approx(2.4, abs=1e-3)
        fx_bytes = z.read("Presets/Channels/FX Plate/2 - Compressor.fxpreset")
        sp.check_class(fx_bytes, sa.S1_NATIVE_COMP_CID)


def test_active_padded_spans_and_wet_return_fader_calibration():
    from mix_automation.v9 import chain as v9_chain

    n = SR * 20
    env = np.zeros(n, dtype=np.float32)
    env[2 * SR : 5 * SR] = 1.0
    env[14 * SR : 17 * SR] = 1.0
    spans = v9_chain._active_padded_spans(env, n, SR, pad_s=1.0)
    assert spans == [(1 * SR, 6 * SR), (13 * SR, 18 * SR)]

    dry = np.ones(SR * 2, dtype=np.float32) * 0.2
    wet_too_quiet = np.stack([dry, dry]) * (10.0 ** (-24.0 / 20.0))
    cal_mask = np.ones(SR * 2, dtype=bool)
    scaled, fader_db, landed_db = v9_chain._calibrate_wet_return_fader_db(
        wet_too_quiet, dry, cal_mask, target_rel_db=-19.0
    )
    assert fader_db == pytest.approx(5.0, abs=0.1)
    assert landed_db == pytest.approx(-19.0, abs=0.1)
    assert float(np.sqrt(np.mean(scaled**2))) > float(np.sqrt(np.mean(wet_too_quiet**2))) * 1.7


def test_formant_mid_spectral_pocket_preserves_side_and_carves_mid():
    from mix_automation.io.audio_loader import _classify_filename_role
    from mix_automation.v9.slice_lab import formant_mid_spectral_pocket

    assert _classify_filename_role("心做し開発用 - サビノイズなし") == "main"
    assert _classify_filename_role("心做し開発用 - Aデカいとこ") == "main"
    assert _classify_filename_role("心做し開発用 - hamori1") == "harmony"
    assert _classify_filename_role("心做し開発用 - コーラス") == "choir"

    rng = np.random.default_rng(13)
    n = SR * 3
    t = np.arange(n) / SR
    mid_in = rng.standard_normal(n) * 0.06
    side_in = rng.standard_normal(n) * 0.05
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)
    voc = (0.14 * np.sin(2.0 * np.pi * 1500.0 * t)).astype(np.float32)

    out = formant_mid_spectral_pocket(inst, voc, SR, max_db=2.5)
    side_out = 0.5 * (out[0] - out[1])
    err_db = 10.0 * np.log10((np.sum((side_out - side_in) ** 2) + 1e-20) / (np.sum(side_in**2) + 1e-20))
    assert err_db < -90.0
    mid_out = 0.5 * (out[0] + out[1])
    assert float(np.std(mid_out)) < float(np.std(mid_in))


def test_backing_coupled_space_envelope_and_post_assembly_distance_lock():
    from mix_automation.v9.slice_lab import (
        backing_coupled_space_envelope,
        post_assembly_distance_lock,
    )

    rng = np.random.default_rng(29)
    n = SR * 8
    inst = rng.standard_normal((2, n)).astype(np.float32) * 0.08
    # Simulate a thin backing break in 4.0..6.0s (-12 dB drop)
    inst[:, 4 * SR : 6 * SR] *= 0.25
    env = backing_coupled_space_envelope(inst, SR, max_atten_db=8.0)
    full_g = float(np.mean(env[1 * SR : 3 * SR]))
    break_g = float(np.mean(env[45 * SR // 10 : 55 * SR // 10]))
    assert break_g < full_g * 0.65

    lead = _harmonic_voice([(0.5, 3.8, 1.0), (4.2, 7.5, 1.0)], 8.0)
    vb = np.stack([lead, lead])
    vb_locked, st = post_assembly_distance_lock(vb, inst, lead, SR, max_trim_db=2.0)
    assert vb_locked.shape == vb.shape
    assert st["after_iqr_db"] < st["before_iqr_db"]


def test_v9_8_density_adaptive_distance_and_pitch_offset():
    from mix_automation.v9 import harmony as v9_harmony

    rng = np.random.default_rng(77)
    n = SR * 6
    t = np.arange(n) / SR
    ballad = np.stack([0.04 * np.sin(2.0 * np.pi * 220.0 * t)] * 2).astype(np.float32)
    rock = rng.standard_normal((2, n)).astype(np.float32) * 0.08
    plan_b = v9_dsp.analyze_backing_space(ballad, SR, tempo_bpm=83.0)
    plan_r = v9_dsp.analyze_backing_space(rock, SR, tempo_bpm=143.0)
    assert plan_b.vocal_target_offset_lu < plan_r.vocal_target_offset_lu - 0.35
    assert plan_r.plate_decay_s <= 1.05

    lead = _harmonic_voice([(0.2, 4.5, 1.0)], 5.0, f0=261.63)
    harm_up = _harmonic_voice([(0.2, 4.5, 1.0)], 5.0, f0=261.63 * (2.0 ** (4.0 / 12.0)))
    sub_oct = _harmonic_voice([(0.2, 4.5, 1.0)], 5.0, f0=261.63 * 0.5)
    assert v9_harmony._estimate_median_semitones(harm_up, lead, SR) == pytest.approx(4.0, abs=0.4)
    assert v9_harmony._estimate_median_semitones(sub_oct, lead, SR) == pytest.approx(-12.0, abs=0.4)


def test_v9_harmony_bus_and_per_stem_pan_s1_export(tmp_path):
    import json
    import zipfile

    import soundfile as sf

    from mix_automation.io.song_builder import DEFAULT_S1_PLUGIN_SPECS, create_vstpreset_bytes
    from mix_automation.v9 import chain as v9_chain
    from mix_automation.v9 import harmony as v9_harmony
    from mix_automation.v9.config import V9_VERSION_TAG
    from mix_automation.v9.plugin_slots import PresetCollector, V9PluginRack, s1_spec_key_for
    from mix_automation.v9.s1_export import check_song_v9, export_v9_song

    v9_dir = tmp_path / "demo_harm_v9"
    stems = v9_dir / "stems"
    stems.mkdir(parents=True)
    n = SR * 4
    mono = np.zeros(n, dtype=np.float32)
    mono[:SR] = 0.04
    stereo = np.stack([mono, mono])
    for fname in ("lead_pre_chain.wav", "lead_dry.wav", "inst_unmasked.wav", "harmonies_dry_sum.wav"):
        sf.write(str(stems / fname), stereo.T, SR, subtype="FLOAT")
    sf.write(str(stems / "aux_01_pre.wav"), mono, SR, subtype="FLOAT")
    sf.write(str(stems / "aux_02_pre.wav"), mono, SR, subtype="FLOAT")

    ch_h1 = "Harm1 (+4st) hamori1"
    ch_sub = "SubOct1 (-12st) hamori2"
    collector = PresetCollector()

    def _add(ch: str, role: str, reg_key: str, meta: dict | None = None) -> None:
        s1_k = s1_spec_key_for(reg_key)
        blob = create_vstpreset_bytes(DEFAULT_S1_PLUGIN_SPECS[s1_k].class_id, f"ST_{role}".encode())
        collector.capture_bytes(ch, role, reg_key, blob, meta=meta)

    for rname in ("verse", "chorus"):
        _add(v9_chain.ROLE_CHANNEL_NAMES[rname], "sculpt_eq", "persistent_q")
    _add(v9_chain.CH_FX_ROOM, "room_reverb", "phoenix_verb", {"fx_fader_db": -2.0})
    _add(v9_chain.CH_FX_PLATE, "main_reverb", "rev_plate_140", {"fx_fader_db": -3.0})
    _add(ch_h1, "aux_eq", "persistent_q")
    _add(ch_h1, "aux_comp", "vca_compressor")
    _add(ch_sub, "aux_eq", "persistent_q")
    _add(ch_sub, "aux_comp", "vca_compressor")
    _add("メイン", "master_limiter", "wave_breaker")
    collector.save_to_dir(v9_dir / "s1_presets")

    aux_manifest = {
        "format": "v9_aux_tracks/1",
        "tracks": [
            {
                "channel": ch_h1,
                "source_file": "hamori1.wav",
                "role": "melodic_harm",
                "median_semitones": 4.0,
                "pan_lr": -0.68,
                "fader_db": -9.5,
                "room_send_db": -6.0,
                "plate_send_db": -9.0,
                "pre_wav": str(stems / "aux_01_pre.wav"),
            },
            {
                "channel": ch_sub,
                "source_file": "hamori2.wav",
                "role": "sub_octave",
                "median_semitones": -12.0,
                "pan_lr": 0.0,
                "fader_db": -15.5,
                "room_send_db": -10.0,
                "plate_send_db": -16.0,
                "pre_wav": str(stems / "aux_02_pre.wav"),
            },
        ],
    }
    (v9_dir / "v9_aux_tracks.json").write_text(json.dumps(aux_manifest), encoding="utf-8")

    rep = {
        "song": "DemoHarm",
        "sr": SR,
        "tempo_bpm": 83.0,
        "plugin_rack": V9PluginRack().to_dict(),
        "balance": {"applied_gain_db": -1.5},
        "space_plan": {"room_send_db": -17.0, "plate_send_db": -15.0},
        "sections": {
            "active_roles": ["verse", "chorus"],
            "role_faders_db": {"verse": 0.0, "chorus": 0.5},
            "drive": [
                {"label": "01_A", "mix_role": "verse", "t0": 0.0, "t1": 2.0, "pre_trim_db": 0.0},
                {"label": "02_C", "mix_role": "chorus", "t0": 2.0, "t1": 4.0, "pre_trim_db": 0.0},
            ],
        },
        "stages": [{"stage": "mix_work_gain", "gain_db": 1.0}],
    }
    (v9_dir / "mix_report.json").write_text(json.dumps(rep), encoding="utf-8")

    exp = export_v9_song(v9_dir, mode="live", load_presets_check=False)
    assert exp["check_issues"] == []
    assert check_song_v9(exp["song"], load_presets=False) == []
    assert f"{V9_VERSION_TAG}_live_3sec_mono_harm.song" in exp["song"]
    assert len(exp["harmony_bus_tracks"]) == 2
    assert exp["harmony_bus_tracks"][0]["pan_s1"] == pytest.approx(0.16, abs=1e-4)

    with zipfile.ZipFile(exp["song"]) as z:
        am = z.read("Devices/audiomixer.xml").decode("utf-8")
        assert f'label="{v9_harmony.BUS_HARMONY}"' in am
        assert f'label="{ch_h1}"' in am
        assert 'pan="0.16"' in am
        assert f'friendlyName="{v9_harmony.BUS_HARMONY}"' in am


def test_v9_8_1_unmerged_overlapping_main_stems_and_multilead_s1_export(tmp_path):
    import itertools
    import json
    import zipfile
    from pathlib import Path

    import soundfile as sf

    from mix_automation.io.song_builder import DEFAULT_S1_PLUGIN_SPECS, create_vstpreset_bytes
    from mix_automation.v9 import chain as v9_chain
    from mix_automation.v9 import lead_stems as v9_ls
    from mix_automation.v9.config import V9_VERSION_TAG
    from mix_automation.v9.plugin_slots import PresetCollector, V9PluginRack, s1_spec_key_for
    from mix_automation.v9.s1_export import check_song_v9, export_v9_song

    # Two overlapping main vocal stems (simulating Eva 2:42 overlap between main 1 and main 2!)
    dur_s = 8.0
    m1 = _harmonic_voice([(0.5, 2.8, 1.0), (5.2, 7.6, 1.0)], dur_s, f0=220.0)
    m2 = _harmonic_voice([(2.4, 4.9, 1.0)], dur_s, f0=260.0)  # overlaps m1 on 2.4..2.8s!
    stems = [
        v9_ls.IndividualMainStem(1, "main 1", "song - main 1.wav", m1),
        v9_ls.IndividualMainStem(2, "main 2", "song - main 2.wav", m2),
    ]
    role_rows = [
        {"label": "01_B", "mix_role": "prechorus", "t0": 0.0, "t1": 5.0, "pre_trim_db": 0.5},
        {"label": "02_C", "mix_role": "chorus", "t0": 5.0, "t1": 8.0, "pre_trim_db": -0.4},
    ]
    clips = v9_ls.extract_unbroken_phrase_clips(stems, [m1, m2], role_rows, SR)
    m1_b = [c for c in clips if c.stem_index == 1 and c.role == "prechorus"]
    m2_b = [c for c in clips if c.stem_index == 2 and c.role == "prechorus"]
    m1_c = [c for c in clips if c.stem_index == 1 and c.role == "chorus"]
    assert len(m1_b) == 1 and len(m2_b) == 1 and len(m1_c) == 1
    # Overlapping phrases stay on separate stems with full overlap range preserved!
    assert m1_b[0].end_s > 2.8 and m2_b[0].start_s < 2.4
    # Adjacent clips of the SAME stem must never overlap each other
    by_stem: dict[int, list[v9_ls.StemPhraseClip]] = {}
    for c in clips:
        by_stem.setdefault(c.stem_index, []).append(c)
    for sc in by_stem.values():
        sc.sort(key=lambda x: x.start_s)
        for a, b in itertools.pairwise(sc):
            assert a.end_s <= b.start_s + 1e-4

    # Verify Studio One multi-lead Section Group Bus export passes check_song_v9 cleanly
    v9_dir = tmp_path / "demo_multilead"
    stems_dir = v9_dir / "stems"
    stems_dir.mkdir(parents=True)
    sf.write(str(stems_dir / "lead_pre_chain.wav"), (m1 + m2), SR, subtype="FLOAT")
    sf.write(str(stems_dir / "lead_dry.wav"), np.stack([m1 + m2, m1 + m2]).T, SR, subtype="FLOAT")
    sf.write(str(stems_dir / "inst_unmasked.wav"), np.zeros((len(m1), 2), dtype=np.float32), SR, subtype="FLOAT")
    sf.write(str(stems_dir / "lead_stem_01_pre.wav"), m1, SR, subtype="FLOAT")
    sf.write(str(stems_dir / "lead_stem_02_pre.wav"), m2, SR, subtype="FLOAT")

    collector = PresetCollector()

    def _add(ch: str, role: str, reg_key: str, meta: dict | None = None) -> None:
        s1_k = s1_spec_key_for(reg_key)
        blob = create_vstpreset_bytes(DEFAULT_S1_PLUGIN_SPECS[s1_k].class_id, f"ML_{role}".encode())
        collector.capture_bytes(ch, role, reg_key, blob, meta=meta)

    for rname in ("prechorus", "chorus"):
        _add(v9_chain.ROLE_CHANNEL_NAMES[rname], "sculpt_eq", "persistent_q")
        _add(v9_chain.ROLE_CHANNEL_NAMES[rname], "level_comp1", "waves_rcomp")
    _add(
        v9_chain.CH_FX_PLATE,
        "main_reverb",
        "rev_plate_140",
        {"fx_fader_db": -2.0, "sc_duck": {"threshold_db": -24.0, "ratio": 4.5, "attack_ms": 8.0, "release_ms": 140.0}},
    )
    _add("メイン", "master_limiter", "wave_breaker")
    collector.save_to_dir(v9_dir / "s1_presets")

    ls_manifest = {
        "format": "v9_lead_stems/1",
        "stems": [
            {
                "index": s.index,
                "tag": s.tag,
                "source_file": s.source_file,
                "pre_wav": str(stems_dir / f"lead_stem_{s.index:02d}_pre.wav"),
                "clips": [
                    {
                        "role": c.role,
                        "start_s": c.start_s,
                        "end_s": c.end_s,
                        "pre_trim_db": c.pre_trim_db,
                        "label": c.label,
                    }
                    for c in clips
                    if c.stem_index == s.index
                ],
            }
            for s in stems
        ],
    }
    (v9_dir / "v9_lead_stems.json").write_text(json.dumps(ls_manifest), encoding="utf-8")
    (v9_dir / "v9_phrase_automation.json").write_text(
        json.dumps(
            {
                "format": "v9_phrase_automation/1",
                "tempo_bpm": 120.0,
                "role_faders_db": {"prechorus": -0.5, "chorus": 0.8},
                "role_breakpoints_s_db": {
                    "prechorus": [[0.0, -0.5], [2.5, 0.2], [5.0, -0.5]],
                    "chorus": [[5.0, 0.8], [6.5, 1.4], [8.0, 0.8]],
                },
            }
        ),
        encoding="utf-8",
    )
    (v9_dir / "v9_space_automation.json").write_text(
        json.dumps(
            {
                "format": "v9_space_automation/1",
                "tempo_bpm": 120.0,
                "channel_delta_s_db": {
                    "FX Plate": [[0.0, 0.0], [2.0, -8.0], [4.0, 0.0]],
                },
            }
        ),
        encoding="utf-8",
    )
    (v9_dir / "mix_report.json").write_text(
        json.dumps(
            {
                "song": "DemoMultiLead",
                "sr": SR,
                "tempo_bpm": 120.0,
                "plugin_rack": V9PluginRack().to_dict(),
                "balance": {"applied_gain_db": -1.0},
                "space_plan": {"plate_send_db": -16.0},
                "sections": {
                    "active_roles": ["prechorus", "chorus"],
                    "role_faders_db": {"prechorus": -0.5, "chorus": 0.8},
                    "drive": role_rows,
                },
                "stages": [{"stage": "mix_work_gain", "gain_db": 1.0}],
            }
        ),
        encoding="utf-8",
    )

    exp = export_v9_song(v9_dir, mode="live", load_presets_check=False)
    assert exp["check_issues"] == []
    assert check_song_v9(exp["song"], load_presets=False) == []
    assert f"{V9_VERSION_TAG}_live_3sec_sc_auto_multilead.song" in exp["song"]
    assert len(exp["multi_stem_lead_tracks"]) == 3  # Lead B [1] main 1, Lead B [2] main 2, Lead C [1] main 1

    with zipfile.ZipFile(exp["song"]) as z:
        am = z.read("Devices/audiomixer.xml").decode("utf-8")
        assert 'label="Lead B [1] main 1"' in am
        assert 'label="Lead B [2] main 2"' in am
        assert '<AudioGroupChannel' in am and 'label="Lead B (Pre-Chorus)"' in am
        assert am.count("/AudioInput01") == 2  # Lead B Bus + Lead C Bus sidechain sends
        # Pure unmerged WAVs exist for main 1 and main 2 independently
        media_dir = Path(exp["out_dir"]) / "s1_media"
        assert (media_dir / "Lead_01_main_1.wav").exists()
        assert (media_dir / "Lead_02_main_2.wav").exists()
        assert not (media_dir / "Vocal_Lead.wav").exists()
        # Upstream Lead B/C Group Buses appear BEFORE Vocal Bus for left-to-right console flow
        assert am.index('label="Lead B (Pre-Chorus)"') < am.index('label="Vocal Bus"')
        # Visible Send Level Automation (AudioSendSlot/sendlevel) emitted with paramVersion="1"
        sg = z.read("Song/song.xml").decode("utf-8")
        assert 'metaIdentity="AudioSendSlot/sendlevel"' in sg
        assert 'paramVersion="1"' in sg
        assert 'visible="1"' in sg
        from mix_automation.v9 import s1_automation as sa

        send_env = sa.decode_envelopex(z.read("Envelopes/Lead_B_1_main_1/センドレベル_FX_Plate.envelopex"))
        assert len(send_env) == 3
        assert send_env[1][1] == pytest.approx(-24.0, abs=0.1)  # -16 dB base - 8 dB break dip!


def test_v9_9_0_boxiness_pocket_and_khs_clipper_slot():
    rng = np.random.default_rng(101)
    t = np.arange(6 * SR) / SR
    # Simulate boxy 410 Hz vocal buildup over normal chest (230 Hz) and presence (2400 Hz)
    voice = (
        0.04 * np.sin(2.0 * np.pi * 230.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 410.0 * t)
        + 0.03 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.003 * rng.standard_normal(len(t))
    ).astype(np.float32)
    inst = (rng.standard_normal((2, len(t))) * 0.04).astype(np.float32)
    cfg = v9_dsp.backing_guided_eq_profile(voice, inst, SR)
    cuts_400 = [
        b for b in cfg["bands"] if b["type"] == "Peaking" and 360.0 <= b["frequency_hz"] <= 460.0 and b["gain_db"] < -0.5
    ]
    assert len(cuts_400) >= 1








