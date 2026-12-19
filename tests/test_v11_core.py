"""Unit tests verifying all 5 architectural principles & Pairwise GP of MIX Automation v11."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v11.analyzer import (
    compute_bidirectional_tonal_targets,
    diagnose_backing,
    diagnose_song,
    diagnose_vocal,
    measure_perceived_distance,
)
from mix_automation.v11.dsp_core import _slew_limit_curve
from mix_automation.v11.models import DistanceCueWeights, V11MacroIntent
from mix_automation.v11.planner import build_chain_plan, format_plan_markdown
from mix_automation.v11.preference_bo import (
    ComparisonRecord,
    PairwiseGP,
    estimate_best_intent,
    propose_next_pair,
    update_distance_cue_weights,
)


def _synth_voice(
    sr: int = 44100,
    dur_s: float = 6.0,
    *,
    mic_mode: str = "neutral",
    dynamic_swing_db: float = 6.0,
    seed: int = 0,
) -> np.ndarray:
    """Synthesize a speech/singing-like harmonic signal with controlled mic color & dynamic swing."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    # Harmonic vocal-like source (F0 ~ 220 Hz + realistic singing-formant rolloff)
    sig = np.zeros(n, dtype=np.float64)
    for k in range(1, 36):
        f = 220.0 * k
        if f > 9000.0:
            break
        amp = 1.0 / (k**1.45)
        sig += amp * np.sin(2.0 * np.pi * f * t + rng.uniform(0, 2 * np.pi))
    sig += 0.006 * rng.standard_normal(n)

    # Syllable amplitude modulation + macro section swing
    syl = 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.0 * t))
    macro = np.where(t < dur_s * 0.5, 10.0 ** (-dynamic_swing_db / 20.0), 1.0)
    sig = sig * syl * macro

    if mic_mode == "dark_muffled":
        sos = signal.butter(2, 1400.0, btype="lowpass", fs=sr, output="sos")
        sig = signal.sosfiltfilt(sos, sig)
    elif mic_mode == "bright_harsh":
        sos_hi = signal.butter(2, [4500.0, 8500.0], btype="bandpass", fs=sr, output="sos")
        sig = sig + 3.2 * signal.sosfiltfilt(sos_hi, sig)
    return (0.18 * sig / max(np.max(np.abs(sig)), 1e-9)).astype(np.float32)


def _synth_backing(
    sr: int = 44100,
    dur_s: float = 6.0,
    *,
    style: str = "warm_sparse",
    seed: int = 1,
) -> np.ndarray:
    """Synthesize contrasting stereo backing tracks (sparse warm vs dense bright rock vs diffuse hall)."""
    rng = np.random.default_rng(seed)
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    base = rng.standard_normal(n)

    if style == "warm_sparse":
        # Sparse acoustic piano-like chord decay with natural crest and silence gaps
        sos = signal.butter(3, 1800.0, btype="lowpass", fs=sr, output="sos")
        chord = np.sin(2.0 * np.pi * 261.6 * t) + 0.7 * np.sin(2.0 * np.pi * 329.6 * t) + 0.5 * np.sin(2.0 * np.pi * 392.0 * t)
        chord += 0.04 * signal.sosfiltfilt(sos, base)
        decay = np.exp(-3.8 * (t % 1.5)) * np.where((t % 1.5) < 0.9, 1.0, 0.02)
        left = chord * decay
        right = chord * decay * 0.95
    elif style == "dense_rock_wall":
        # Continuous compressed broadband wall with high harmonic grit
        sos = signal.butter(2, [120.0, 7500.0], btype="bandpass", fs=sr, output="sos")
        ch = np.tanh(3.5 * signal.sosfiltfilt(sos, base))
        left = ch + 0.25 * signal.sosfiltfilt(sos, rng.standard_normal(n))
        right = ch + 0.25 * signal.sosfiltfilt(sos, rng.standard_normal(n))
    elif style == "bright_diffuse_ballad":
        # Bright wide uncorrelated stereo ambience with gaps
        sos = signal.butter(2, [400.0, 9500.0], btype="bandpass", fs=sr, output="sos")
        d_l = signal.sosfiltfilt(sos, rng.standard_normal(n))
        d_r = signal.sosfiltfilt(sos, rng.standard_normal(n))
        gate = np.where((t % 2.0) < 1.1, 1.0, 0.25)
        left = d_l * gate
        right = d_r * gate
    else:
        left = right = base
    st = np.stack([left, right], axis=0)
    return (0.25 * st / max(np.max(np.abs(st)), 1e-9)).astype(np.float32)


def test_principle1_bidirectional_tonal_targets_allow_dark_mic_boost_and_harsh_cut() -> None:
    sr = 44100
    bright_bk = diagnose_backing(_synth_backing(sr, style="bright_diffuse_ballad"), sr)
    warm_bk = diagnose_backing(_synth_backing(sr, style="warm_sparse"), sr)

    dark_v = diagnose_vocal(_synth_voice(sr, mic_mode="dark_muffled"), sr)
    harsh_v = diagnose_vocal(_synth_voice(sr, mic_mode="bright_harsh"), sr)

    t_dark = compute_bidirectional_tonal_targets(dark_v, bright_bk)
    t_harsh = compute_bidirectional_tonal_targets(harsh_v, warm_bk)

    assert dark_v.mic_character == "dark_muffled"
    assert t_dark["presence"] > 1.0, f"Dark client mic MUST be allowed >=2kHz boost, got {t_dark}"
    assert t_harsh["sibilance_harsh"] < -1.0, f"Harsh mic over warm backing must be cut, got {t_harsh}"


def test_principle2_and_3_dynamic_chain_selection_and_vocal_first_discipline() -> None:
    sr = 44100
    # Case A: controlled voice over sparse warm acoustic backing -> 1 comp, saturation OFF, ducking OFF
    v_calm = _synth_voice(sr, mic_mode="neutral", dynamic_swing_db=2.0)
    b_sparse = _synth_backing(sr, style="warm_sparse")
    diag_sparse = diagnose_song(v_calm, b_sparse, sr, song_name="sparse_ballad", tempo_bpm=84.0)
    plan_sparse = build_chain_plan(diag_sparse)

    assert plan_sparse.comp_stage_count == 1
    assert plan_sparse.saturation_enabled is False
    assert plan_sparse.backing_ducking_enabled is False
    assert not any(s.role == "harmonic_saturator" for s in plan_sparse.lead_stages)

    # Case B: wide dynamic voice over dense rock wall -> 3 comp stages, saturation ON
    v_wild = _synth_voice(sr, mic_mode="neutral", dynamic_swing_db=16.0)
    b_rock = _synth_backing(sr, style="dense_rock_wall")
    diag_rock = diagnose_song(v_wild, b_rock, sr, song_name="rock_wall", tempo_bpm=142.0)
    plan_rock = build_chain_plan(diag_rock)

    assert plan_rock.comp_stage_count == 3
    assert plan_rock.saturation_enabled is True
    assert plan_rock.backing_ducking_enabled is False
    assert any(s.role == "bus_glue_comp" for s in plan_rock.bus_stages)

    md = format_plan_markdown(diag_rock, plan_rock)
    assert "3 段" in md and "Vocal_Lead" in md


def test_principle4_distance_model_and_slew_bound_discipline() -> None:
    sr = 44100
    v = _synth_voice(sr, dynamic_swing_db=8.0)
    b = _synth_backing(sr, style="dense_rock_wall")
    vw = np.stack([v, v], axis=0)
    tel, fwd = measure_perceived_distance(vw, v, b, sr)

    assert np.isfinite(tel.mid_margin_db)
    assert np.isfinite(tel.hf_forward_db)
    assert tel.micro_instability_db > 0.0
    assert fwd.size > 10

    # Slew & +/-3 dB hard cap verification
    wild = np.array([-8.0, 9.0, -9.0, 8.0, 8.0, -8.0] * 10, dtype=np.float64)
    clamped = _slew_limit_curve(wild, hop_s=0.05, max_slew_db_per_s=1.2, max_abs_db=3.0)
    assert float(np.max(np.abs(clamped))) <= 3.0 + 1e-9
    max_step = float(np.max(np.abs(np.diff(clamped))))
    assert max_step <= 1.2 * 0.05 + 1e-6


def test_principle5_diffuse_space_adapts_bright_vs_warm_without_hardcoding() -> None:
    sr = 44100
    v = _synth_voice(sr)
    d_warm = diagnose_song(v, _synth_backing(sr, style="warm_sparse"), sr, song_name="warm", tempo_bpm=100.0)
    d_bright = diagnose_song(v, _synth_backing(sr, style="bright_diffuse_ballad"), sr, song_name="bright", tempo_bpm=100.0)

    p_warm = build_chain_plan(d_warm)
    p_bright = build_chain_plan(d_bright)

    assert p_bright.space.plate_lpf_hz > p_warm.space.plate_lpf_hz + 1000.0
    assert d_bright.backing.diffuse_energy_ratio > d_warm.backing.diffuse_energy_ratio


def test_preferential_bo_pairwise_gp_and_distance_weight_learning() -> None:
    # Synthetic ground-truth preference: deeper (-1.5 dB) & tighter (+0.7) is preferred
    target = V11MacroIntent(depth_offset_db=-1.5, compression_tightness=0.7, tonal_warmth=0.4).to_vector()

    records: list[ComparisonRecord] = []
    for r in range(1, 10):
        ca, cb = propose_next_pair(records, seed=r)
        va, vb = ca.to_vector(), cb.to_vector()
        da = float(np.linalg.norm(va - target))
        db = float(np.linalg.norm(vb - target))
        win = "A" if da < db else "B"
        records.append(
            ComparisonRecord(
                round_idx=r,
                cand_a=ca.to_dict(),
                cand_b=cb.to_dict(),
                winner=win,
                reasons=["コンプの張り付き・密度が良い"],
                memo="",
                telemetry_a={"mid_margin_db": 0.2, "hf_forward_db": 0.0, "micro_instability_db": 4.8, "spatial_dryness_db": 0.1},
                telemetry_b={"mid_margin_db": 1.5, "hf_forward_db": 2.0, "micro_instability_db": 7.5, "spatial_dryness_db": 1.2},
                timestamp="2026-12-16T19:00:00",
            )
        )

    best = estimate_best_intent(records)
    # Pairwise GP should move cleanly toward negative depth_offset_db and positive compression_tightness
    assert best.depth_offset_db < 0.0
    assert best.compression_tightness > 0.0

    w0 = DistanceCueWeights()
    w1 = update_distance_cue_weights(
        w0,
        {"mid_margin_db": 0.2, "hf_forward_db": 0.0, "micro_instability_db": 4.8, "spatial_dryness_db": 0.1},
        {"mid_margin_db": 1.5, "hf_forward_db": 2.0, "micro_instability_db": 7.5, "spatial_dryness_db": 1.2},
        ["コンプの張り付き・密度が良い"],
    )
    assert w1.micro_instability > w0.micro_instability
    assert abs(w1.mid_margin + w1.hf_forward + w1.micro_instability + w1.spatial_dryness - 1.0) < 1e-3

    # Sanity check direct PairwiseGP monotonicity
    gp = PairwiseGP()
    X = np.array([[0.1] * 8, [0.9] * 8])
    gp.fit(X, [(0, 1, 1.0)])
    mu, _sd = gp.predict(X)
    assert mu[0] > mu[1]


def test_multi_song_context_conditioned_anchor_prediction() -> None:
    from mix_automation.v11.engine import predict_intent_from_anchors, song_context_features

    sr = 44100
    v = _synth_voice(sr)
    d_sparse = diagnose_song(v, _synth_backing(sr, style="warm_sparse"), sr, song_name="warm_song", tempo_bpm=100.0)
    d_rock = diagnose_song(v, _synth_backing(sr, style="dense_rock_wall"), sr, song_name="rock_song", tempo_bpm=142.0)

    anchors = {
        "warm_song": {
            "song_features": song_context_features(d_sparse),
            "best_intent": V11MacroIntent(depth_offset_db=-1.4, compression_tightness=0.8).to_dict(),
            "rounds_completed": 4,
        },
        "rock_song": {
            "song_features": song_context_features(d_rock),
            "best_intent": V11MacroIntent(depth_offset_db=+0.8, compression_tightness=0.2).to_dict(),
            "rounds_completed": 4,
        },
    }
    pred_warm = predict_intent_from_anchors(d_sparse, anchors)
    pred_rock = predict_intent_from_anchors(d_rock, anchors)

    assert pred_warm.depth_offset_db < -0.5, f"Warm song should inherit tucked anchor, got {pred_warm}"
    assert pred_rock.depth_offset_db > 0.2, f"Dense rock song should inherit forward anchor, got {pred_rock}"
    assert pred_rock.depth_offset_db - pred_warm.depth_offset_db > 1.0


def test_chorus_only_partial_recording_selects_sung_span_and_rejects_noise_floor() -> None:
    from mix_automation.v11.engine import select_representative_slice

    sr = 44100
    rng = np.random.default_rng(123)
    # 120s track with -36 dB room noise floor everywhere, and singing ONLY at 50s..70s
    total_n = sr * 120
    vocal = (0.014 * rng.standard_normal(total_n)).astype(np.float32)  # ~ -37 dB room floor
    sung = _synth_voice(sr, dur_s=20.0, mic_mode="neutral") * 1.4
    vocal[sr * 50 : sr * 70] += sung
    inst = _synth_backing(sr, dur_s=120.0, style="dense_rock_wall")

    s0, s1 = select_representative_slice(vocal, inst, sr, slice_dur_s=36.0)
    assert 46.0 <= s0 <= 51.0, f"Slice must start right before chorus at 50s, got {s0}..{s1}"
    assert 69.0 <= s1 <= 75.0, f"Slice must cover entire chorus ending at 70s, got {s0}..{s1}"


# ---------------------------------------------------------------------------
# Stage 1: measurement-foundation extensions (no audio-processing changes)
# ---------------------------------------------------------------------------


def _synth_onset_notes(
    sr: int = 44100,
    *,
    burst_amp: float = 0.3,
    n_notes: int = 8,
    period_s: float = 0.5,
    f0: float = 220.0,
    seed: int = 3,
) -> tuple[np.ndarray, np.ndarray]:
    """Decaying harmonic notes, each with a short HF-rich noise burst at its onset."""
    rng = np.random.default_rng(seed)
    n = int(sr * (n_notes * period_s + 0.5))
    x = np.zeros(n, dtype=np.float64)
    onsets = 0.25 + period_s * np.arange(n_notes)
    burst_n = int(0.015 * sr)
    burst = rng.standard_normal(burst_n) * np.hanning(2 * burst_n)[burst_n:]
    tn = np.arange(int(period_s * sr), dtype=np.float64) / sr
    note = np.zeros_like(tn)
    for k in range(1, 21):
        note += np.sin(2.0 * np.pi * f0 * k * tn) / k
    note *= np.exp(-tn / 0.35)
    for t0 in onsets:
        i0 = round(t0 * sr)
        x[i0 : i0 + tn.size] += 0.2 * note
        x[i0 : i0 + burst_n] += burst_amp * burst
    x += 1e-4 * rng.standard_normal(n)
    return x, onsets


def test_stage1_onset_ratios_monotonic_and_scale_invariant() -> None:
    from mix_automation.v11.analyzer import measure_onset_ratios

    sr = 44100
    hf_vals, bb_vals = [], []
    for amp in (0.05, 0.2, 0.8):
        x, onsets = _synth_onset_notes(sr, burst_amp=amp)
        r = measure_onset_ratios(x, sr, onsets)
        hf_vals.append(r["hf_med_db"])
        bb_vals.append(r["bb_med_db"])
        for g_db in (-12.0, 12.0):
            r_g = measure_onset_ratios(x * 10.0 ** (g_db / 20.0), sr, onsets)
            for key in ("hf_med_db", "hf_p80_db", "bb_med_db", "bb_p80_db"):
                assert abs(r_g[key] - r[key]) <= 0.02, (amp, g_db, key)
    assert hf_vals[0] < hf_vals[1] < hf_vals[2], hf_vals
    assert bb_vals[0] < bb_vals[1] < bb_vals[2], bb_vals

    # Too few onsets / out-of-range windows -> safe zeros
    x, onsets = _synth_onset_notes(sr)
    z = measure_onset_ratios(x, sr, onsets[:1])
    assert z["hf_med_db"] == 0.0 and z["bb_med_db"] == 0.0
    z2 = measure_onset_ratios(x, sr, np.array([-1.0, x.size / sr + 1.0]))
    assert z2["hf_med_db"] == 0.0 and z2["bb_med_db"] == 0.0


def test_stage1_latency_alignment_and_chain_onset_gain() -> None:
    from mix_automation.v11.analyzer import (
        align_signal_lag,
        detect_vocal_onsets,
        measure_onset_ratios,
        shift_aligned,
    )

    sr = 44100
    raw, _ = _synth_onset_notes(sr, burst_amp=0.05)
    lat = round(0.012 * sr)
    proc = 1.7 * np.concatenate([np.zeros(lat), raw[:-lat]])

    assert align_signal_lag(raw, proc, sr) == lat
    assert align_signal_lag(proc, raw, sr) == -lat
    assert np.allclose(shift_aligned(proc, lat)[: raw.size - lat], 1.7 * raw[: raw.size - lat])

    onsets = detect_vocal_onsets(raw, sr)
    assert onsets.size >= 4

    # Unaligned measurement would be clearly biased by the latency ...
    naive_gap = abs(measure_onset_ratios(proc, sr, onsets)["hf_med_db"] - measure_onset_ratios(raw, sr, onsets)["hf_med_db"])
    assert naive_gap > 1.0

    # ... but the chain onset gain of a pure (gain + latency) chain is ~0 after alignment
    inst = 0.01 * np.random.default_rng(5).standard_normal((2, raw.size))
    vw = np.stack([proc, proc], axis=0)
    tel, _ = measure_perceived_distance(vw, proc, inst, sr, raw_vocal_mono=raw)
    assert abs(tel.chain_onset_gain_hf_db) <= 0.3
    assert abs(tel.chain_onset_gain_bb_db) <= 0.3
    assert tel.onset_ratio_hf_db != 0.0


def test_stage1_f0_p5_estimation_accuracy() -> None:
    from mix_automation.v11.analyzer import estimate_vocal_f0_p5

    sr = 44100
    t = np.arange(int(sr * 3.0), dtype=np.float64) / sr
    for f0 in (130.0, 260.0):
        sig = np.zeros_like(t)
        for k in range(1, 40):
            if f0 * k > 5000.0:
                break
            sig += np.sin(2.0 * np.pi * f0 * k * t + 0.3 * k) / k**1.2
        sig *= 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * 2.5 * t))
        sig = 0.2 * sig / np.max(np.abs(sig))
        est = estimate_vocal_f0_p5(sig, sr)
        assert abs(est - f0) / f0 <= 0.06, (f0, est)

    assert estimate_vocal_f0_p5(np.zeros(sr), sr) == 0.0


def test_stage1_direct_fx_wet_active_and_gap_separation() -> None:
    sr = 44100
    rng = np.random.default_rng(11)
    n = int(sr * 5.0)
    t = np.arange(n, dtype=np.float64) / sr
    sung = ((t >= 0.0) & (t < 1.0)) | ((t >= 2.0) & (t < 3.0)) | ((t >= 4.0) & (t < 5.0))
    dry = np.where(sung, 0.2 * np.sin(2.0 * np.pi * 220.0 * t), 0.0)
    p_dry_act = float(np.mean(dry[sung] ** 2))

    act_db, gap_db = -10.0, -25.0
    wet_lvl = np.where(sung, 10.0 ** (act_db / 20.0), 10.0 ** (gap_db / 20.0)) * np.sqrt(p_dry_act)
    wet = rng.standard_normal((2, n)) * wet_lvl[None, :]
    vw = np.stack([dry, dry], axis=0) + wet
    inst = 0.01 * rng.standard_normal((2, n))

    tel_legacy, fwd_legacy = measure_perceived_distance(vw, dry, inst, sr, backing_diffuse_ratio=0.25)
    tel, fwd = measure_perceived_distance(vw, dry, inst, sr, backing_diffuse_ratio=0.25, fx_wet_stereo=wet)

    assert abs(tel.wet_ratio_active_db - act_db) <= 0.5, tel.wet_ratio_active_db
    assert abs(tel.wet_ratio_gap_db - gap_db) <= 0.5, tel.wet_ratio_gap_db
    target = 0.08 + 0.45 * 0.25
    expected_dry = 10.0 * np.log10(target / (10.0 ** (act_db / 10.0) / (1.0 + 10.0 ** (act_db / 10.0))))
    assert abs(tel.spatial_dryness_direct_db - expected_dry) <= 0.5

    # Legacy cues and the forwardness trajectory are untouched by the new optional inputs
    for key in ("mid_margin_db", "hf_forward_db", "micro_instability_db", "spatial_dryness_db", "composite_distance_score"):
        assert getattr(tel, key) == getattr(tel_legacy, key), key
    assert np.array_equal(fwd, fwd_legacy)


def test_stage2_feature_flags_legacy_preset_and_roundtrip() -> None:
    from mix_automation.v11.models import (
        PLANNER_VERSION,
        SPACE_BASELINE_VERSION,
        V11_2_FLAG_NAMES,
        V11FeatureFlags,
    )

    legacy = V11FeatureFlags.legacy_v11_0()
    assert not any(legacy.to_dict().values())
    # Default = v11.1: every v11.1 switch on, every v11.2 (M4) switch off
    default_d = V11FeatureFlags().to_dict()
    assert all(v for k, v in default_d.items() if k not in V11_2_FLAG_NAMES)
    assert not any(default_d[k] for k in V11_2_FLAG_NAMES)
    assert V11FeatureFlags.from_dict(legacy.to_dict()) == legacy
    custom = V11FeatureFlags(dynamic_onset_tamer=False)
    assert V11FeatureFlags.from_dict(custom.to_dict()) == custom
    assert V11FeatureFlags.from_dict({}) == V11FeatureFlags()

    sr = 44100
    diag = diagnose_song(_synth_voice(sr), _synth_backing(sr), sr, song_name="flags_song", tempo_bpm=100.0)
    plan = build_chain_plan(diag, V11MacroIntent(), feature_flags=legacy)
    assert plan.feature_flags == legacy
    assert plan.planner_version == PLANNER_VERSION
    assert plan.space_baseline_version == SPACE_BASELINE_VERSION
    assert plan.to_dict()["feature_flags"]["f0_adaptive_hpf"] is False
    md = format_plan_markdown(diag, plan)
    assert PLANNER_VERSION in md
    assert "ON: `-`" in md and "dynamic_lowmid_tamer" in md

    from mix_automation.v11.models import default_feature_flags

    plan_default = build_chain_plan(diag, V11MacroIntent())
    assert plan_default.feature_flags == default_feature_flags() == V11FeatureFlags.v11_2_base()


def test_stage2_anchor_space_version_alignment_non_destructive() -> None:
    import copy

    from mix_automation.v11.engine import (
        align_anchor_intent_for_planner,
        infer_anchor_space_baseline_version,
        predict_intent_from_anchors,
        song_context_features,
    )

    sr = 44100
    diag = diagnose_song(_synth_voice(sr), _synth_backing(sr), sr, song_name="legacy_song", tempo_bpm=100.0)
    feat = song_context_features(diag)
    legacy_anchor = {
        "song_features": feat,
        "best_intent": V11MacroIntent(space_amount=-0.04).to_dict(),
        "rounds_completed": 6,
        "updated_at": "2026-12-16T22:10:00",
    }
    current_anchor = {
        "song_features": feat,
        "best_intent": V11MacroIntent(space_amount=-0.04).to_dict(),
        "rounds_completed": 6,
        "updated_at": "2026-12-19T10:00:00",
    }
    assert infer_anchor_space_baseline_version(legacy_anchor) == 1
    assert infer_anchor_space_baseline_version(current_anchor) == 2
    assert infer_anchor_space_baseline_version({"best_intent": {}}) == 2
    assert infer_anchor_space_baseline_version({**legacy_anchor, "space_baseline_version": 2}) == 2

    snapshot = copy.deepcopy(legacy_anchor)
    aligned = align_anchor_intent_for_planner(legacy_anchor)
    assert abs(aligned.space_amount - (-0.04 - 1.9 / 3.5)) < 1e-3
    assert abs(aligned.space_amount - (-0.58)) < 0.01
    assert aligned.depth_offset_db == V11MacroIntent().depth_offset_db
    assert legacy_anchor == snapshot, "alignment must not mutate the stored anchor"
    assert align_anchor_intent_for_planner(current_anchor).space_amount == -0.04

    # Zero prior weight + single anchor => prediction equals the (aligned or raw) anchor intent
    pred_aligned = predict_intent_from_anchors(diag, {"s": legacy_anchor}, neutral_prior_weight=0.0)
    pred_raw = predict_intent_from_anchors(
        diag, {"s": legacy_anchor}, neutral_prior_weight=0.0, align_space_version=False
    )
    pred_current = predict_intent_from_anchors(diag, {"s": current_anchor}, neutral_prior_weight=0.0)
    assert abs(pred_aligned.space_amount - (-0.58)) < 0.01
    assert abs(pred_raw.space_amount - (-0.04)) < 0.01
    assert abs(pred_current.space_amount - (-0.04)) < 0.01
    assert legacy_anchor == snapshot


def _synth_pitched_voice(sr: int, f0: float, *, rumble_amp: float = 0.0, dur_s: float = 6.0) -> np.ndarray:
    t = np.arange(int(sr * dur_s), dtype=np.float64) / sr
    sig = np.zeros_like(t)
    for k in range(1, 40):
        if f0 * k > 9000.0:
            break
        sig += np.sin(2.0 * np.pi * f0 * k * t + 0.3 * k) / k**1.45
    sig *= 0.55 + 0.45 * np.maximum(0.0, np.sin(2.0 * np.pi * 3.0 * t))
    sig = sig / np.max(np.abs(sig))
    sig += rumble_amp * np.sin(2.0 * np.pi * 55.0 * t)
    return (0.18 * sig / np.max(np.abs(sig))).astype(np.float32)


def test_stage3_f0_adaptive_hpf_and_legacy_reversibility() -> None:
    from mix_automation.v11.models import V11FeatureFlags

    sr = 44100
    bk = _synth_backing(sr)

    def _pre_eq(diag, flags):  # type: ignore[no-untyped-def]
        plan = build_chain_plan(diag, V11MacroIntent(), feature_flags=flags)
        stages = [s for s in plan.lead_stages if s.slot_id == "pre_eq"]
        assert len(stages) == 1
        return stages[0]

    d_high = diagnose_song(_synth_pitched_voice(sr, 240.0), bk, sr, song_name="high", tempo_bpm=100.0)
    d_low = diagnose_song(_synth_pitched_voice(sr, 115.0, rumble_amp=0.4), bk, sr, song_name="low", tempo_bpm=100.0)
    assert d_high.vocal.f0_p5_hz > 0.0 and d_low.vocal.f0_p5_hz > 0.0

    hi = _pre_eq(d_high, V11FeatureFlags())
    assert 150.0 <= hi.params["hpf_hz"] <= 160.0
    assert hi.params["hpf_slope"] == 18.0
    assert "F0_p5=" in hi.reason and "/18dB" in hi.reason

    lo = _pre_eq(d_low, V11FeatureFlags())
    assert 75.0 <= lo.params["hpf_hz"] <= 98.0
    assert lo.params["hpf_hz"] < d_low.vocal.f0_p5_hz
    assert lo.params["hpf_slope"] == 24.0
    assert "/24dB" in lo.reason

    legacy = V11FeatureFlags.legacy_v11_0()
    for diag in (d_high, d_low):
        st = _pre_eq(diag, legacy)
        assert st.params["hpf_hz"] in (85.0, 100.0)
        assert st.params["hpf_slope"] == 18.0
        assert "F0_p5=" not in st.reason


_STAGE4_BASE: list = []


def _stage4_diag(
    *,
    prox_dev: float = 0.0,
    box_dev: float = 0.0,
    onset_hf_p80: float = 0.0,
    onset_bb_p80: float = 0.0,
    mic: str = "boxy_roomy",
    packing: float = 0.50,
    tilt: float = -5.1,
    crest: float = 13.0,
):  # type: ignore[no-untyped-def]
    from dataclasses import replace

    if not _STAGE4_BASE:
        sr = 44100
        _STAGE4_BASE.append(diagnose_song(_synth_voice(sr, seed=4), _synth_backing(sr), sr, song_name="stage4", tempo_bpm=100.0))
    base = _STAGE4_BASE[0]
    ltass = dict(base.vocal.ltass_dev_db)
    ltass.update({"chest_prox": prox_dev, "box_lowmid": box_dev, "sibilance_harsh": 0.0, "sub_rumble": -26.0})
    vocal = replace(
        base.vocal,
        ltass_dev_db=ltass,
        onset_ratio_hf_p80_db=onset_hf_p80,
        onset_ratio_bb_p80_db=onset_bb_p80,
        mic_character=mic,
        resonance_severity_db=2.0,
        resonance_peaks_hz=(),
        crest_db=crest,
        micro_dyn_p90_p10_db=5.0,
        macro_swing_p95_p15_db=9.0,
        f0_p5_hz=0.0,
    )
    backing = replace(base.backing, packing_density=packing, spectral_tilt_db_per_oct=tilt, backing_archetype="warm_band")
    deltas = dict(base.tonal_target_delta_db)
    deltas.update({"chest_prox": -2.0, "box_lowmid": -2.0, "presence": 0.0, "sibilance_harsh": 0.0, "air": 0.0})
    return replace(base, vocal=vocal, backing=backing, tonal_target_delta_db=deltas)


def _stage(plan, slot_id: str):  # type: ignore[no-untyped-def]
    found = [s for s in plan.lead_stages if s.slot_id == slot_id]
    return found[0] if found else None


def test_stage4_planner_dynamic_bands_selection_caps_and_soothe_guard() -> None:
    from mix_automation.v11.models import V11FeatureFlags

    # Chest-dominant boom + strong HF onsets -> lowmid_boom (~262 Hz) then hf_onset (4800 Hz)
    d = _stage4_diag(prox_dev=4.0, box_dev=2.0, onset_hf_p80=3.0)
    plan = build_chain_plan(d, V11MacroIntent(), feature_flags=V11FeatureFlags())
    post = _stage(plan, "post_eq")
    assert post is not None and post.plugin_key == "persistent_q"
    dyn = post.params["dynamic_bands"]
    assert [b["kind"] for b in dyn] == ["lowmid_boom", "hf_onset"]
    lm, hf = dyn
    assert lm["freq_hz"] == 262.0 and lm["attack_ms"] == 12.0 and lm["release_ms"] == 110.0
    assert lm["ratio"] == 4.5 and lm["knee_db"] == 1.5 and lm["q"] == 1.35 and lm["max_bottom50_atten_db"] == 0.5
    assert lm["max_range_db"] == 2.25 and lm["target_top20_atten_db"] == 1.95
    assert hf["freq_hz"] == 4800.0 and hf["attack_ms"] == 0.8 and hf["release_ms"] == 30.0
    assert hf["q"] == 1.2 and hf["ratio"] == 5.0 and hf["knee_db"] == 1.5 and hf["max_range_db"] == 4.5
    assert hf["target_chain_onset_gain_hf_db"] == 0.5 and hf["max_vowel_atten_db"] == 0.75
    assert hf["min_selectivity_ratio"] == 1.4
    # Static post-EQ low-mid cuts are handed over to the dynamic band
    assert all(b["band"] not in ("chest_prox", "box_lowmid") for b in post.params["bands"])
    assert "dyn[lowmid_boom@262Hz, hf_onset@4800Hz]" in post.reason
    assert any("dyn[lowmid_boom@262Hz" in s for s in plan.summary_lines)
    # Soothe2 keeps off the dynamic low-mid band
    soothe = _stage(plan, "pre_soothe")
    assert soothe is not None and soothe.params["focus_lo_hz"] == 600.0

    # Box-dominant boom -> 420 Hz, total cut capped at 6.5 dB including the 3.5 dB pre-EQ cut
    d_box = _stage4_diag(prox_dev=0.0, box_dev=9.0)
    flags_lm = V11FeatureFlags(dynamic_onset_tamer=False)
    post_box = _stage(build_chain_plan(d_box, V11MacroIntent(), feature_flags=flags_lm), "post_eq")
    assert post_box is not None
    (lm_box,) = post_box.params["dynamic_bands"]
    assert lm_box["freq_hz"] == 420.0
    assert lm_box["max_range_db"] == 3.0
    assert lm_box["target_top20_atten_db"] == 2.7

    # Upper-mid Soothe2 overlap -> depth relaxed to 80%
    d_bright = _stage4_diag(onset_hf_p80=3.0, mic="bright_harsh")
    s_on = _stage(build_chain_plan(d_bright, V11MacroIntent(), feature_flags=V11FeatureFlags()), "pre_soothe")
    s_off = _stage(
        build_chain_plan(d_bright, V11MacroIntent(), feature_flags=V11FeatureFlags(dynamic_onset_tamer=False)),
        "pre_soothe",
    )
    assert s_on is not None and s_off is not None
    assert s_on.params["focus_lo_hz"] == 1800.0
    assert s_on.params["depth"] == round(s_off.params["depth"] * 0.80, 2)

    # No low-mid excess and onset tamer off -> no dynamic bands, no dynamic_bands key
    d_clean = _stage4_diag(prox_dev=1.0, box_dev=1.0, onset_hf_p80=3.0)
    plan_clean = build_chain_plan(d_clean, V11MacroIntent(), feature_flags=V11FeatureFlags(dynamic_onset_tamer=False))
    post_clean = _stage(plan_clean, "post_eq")
    assert post_clean is None or "dynamic_bands" not in post_clean.params


def test_stage4_comp1_attack_uses_bb_onset_ratio_when_enabled() -> None:
    from mix_automation.v11.models import V11FeatureFlags

    for bb, crest in ((0.5, 13.0), (4.0, 13.0), (9.0, 16.0)):
        d = _stage4_diag(onset_bb_p80=bb, crest=crest, packing=0.50)
        plan_new = build_chain_plan(d, V11MacroIntent(), feature_flags=V11FeatureFlags())
        plan_old = build_chain_plan(d, V11MacroIntent(), feature_flags=V11FeatureFlags(onset_based_comp1_attack=False))
        assert plan_new.comp_stage_count == 2 and plan_old.comp_stage_count == 2
        c_new = _stage(plan_new, "comp_1")
        c_old = _stage(plan_old, "comp_1")
        assert c_new is not None and c_old is not None
        exp_new = round(float(np.clip(4.5 - 0.65 * max(0.0, bb - 1.0), 1.2, 4.5)), 1)
        exp_old = round(float(np.clip(5.0 - 0.35 * max(0.0, crest - 11.0), 1.0, 5.0)), 1)
        assert c_new.params["attack_ms"] == exp_new
        assert c_old.params["attack_ms"] == exp_old
        assert 1.2 <= c_new.params["attack_ms"] <= 4.5
    assert _stage(build_chain_plan(_stage4_diag(onset_bb_p80=9.0), V11MacroIntent()), "comp_1").params["attack_ms"] == 1.2


def test_stage4_legacy_flags_disable_all_stage4_changes() -> None:
    from mix_automation.v11.models import V11FeatureFlags

    legacy = V11FeatureFlags.legacy_v11_0()
    stage4_off = V11FeatureFlags(dynamic_onset_tamer=False, dynamic_lowmid_tamer=False, onset_based_comp1_attack=False)
    for mic in ("boxy_roomy", "bright_harsh"):
        d = _stage4_diag(prox_dev=4.0, box_dev=4.0, onset_hf_p80=3.5, onset_bb_p80=6.0, mic=mic)
        p_leg = build_chain_plan(d, V11MacroIntent(), feature_flags=legacy)
        p_off = build_chain_plan(d, V11MacroIntent(), feature_flags=stage4_off)
        p_new = build_chain_plan(d, V11MacroIntent(), feature_flags=V11FeatureFlags())

        post_leg = _stage(p_leg, "post_eq")
        assert post_leg is not None
        assert "dynamic_bands" not in post_leg.params and "dyn[" not in post_leg.reason
        # Old double-cut subtraction (x0.35) is kept: static low-mid cuts stay on the post-EQ
        g = {b["band"]: b["gain_db"] for b in post_leg.params["bands"]}
        assert g.get("chest_prox", 0.0) < 0.0 and g.get("box_lowmid", 0.0) < 0.0
        soothe_leg = _stage(p_leg, "pre_soothe")
        assert soothe_leg is not None
        assert soothe_leg.params["focus_lo_hz"] == (1800.0 if mic == "bright_harsh" else 450.0)
        assert "分担" not in soothe_leg.reason
        exp_atk = round(float(np.clip(5.0 - 0.35 * max(0.0, d.vocal.crest_db - 11.0), 1.0, 5.0)), 1)
        assert _stage(p_leg, "comp_1").params["attack_ms"] == exp_atk

        # The Stage-4 flags alone fully restore every Stage-4-affected stage
        for slot in ("pre_soothe", "comp_1", "comp_2", "saturation", "post_eq", "post_deess"):
            a, b_ = _stage(p_off, slot), _stage(p_leg, slot)
            assert (a is None) == (b_ is None)
            if a is not None:
                assert (a.plugin_key, a.params, a.reason) == (b_.plugin_key, b_.params, b_.reason)
        # ...while the default flags actually change them
        assert "dynamic_bands" in _stage(p_new, "post_eq").params


def test_stage4_dynamic_calibration_and_slot_reset_with_mock_pq() -> None:
    """Verify _configure_persistent_q_bands slot reset and _calibrate_post_eq_dynamic_bands guards."""
    from mix_automation.v11.dsp_core import (
        _calibrate_post_eq_dynamic_bands,
        _configure_persistent_q_bands,
    )

    class _FakeParam:
        def __init__(self, vv=None):  # type: ignore[no-untyped-def]
            self.valid_values = vv

    class _MockPQ:
        def __init__(self, *, noop_mode: bool = False) -> None:
            self._noop = noop_mode
            self.parameters: dict[str, _FakeParam] = {"bypass": _FakeParam([False, True]), "mix": _FakeParam()}
            self._vals: dict[str, object] = {"bypass": False, "mix": 100.0}
            for i in range(1, 19):
                for suf, default in (
                    ("enabled", False),
                    ("dynamic", False),
                    ("spectral", False),
                    ("type", "Peaking"),
                    ("frequency", 1000.0),
                    ("gain", 0.0),
                    ("q", 1.0),
                    ("slope", 18.0),
                    ("threshold", -20.0),
                    ("dynamic_range", 0.0),
                    ("ratio", 2.0),
                    ("knee", 6.0),
                    ("attack", 10.0),
                    ("release", 100.0),
                ):
                    k = f"band_{i}_{suf}"
                    self.parameters[k] = _FakeParam([False, True] if isinstance(default, bool) else None)
                    self._vals[k] = default

        def __getattr__(self, name: str):  # type: ignore[no-untyped-def]
            if name in self._vals:
                return self._vals[name]
            raise AttributeError(name)

        def __setattr__(self, name: str, value: object) -> None:
            if name.startswith("_") or name == "parameters":
                super().__setattr__(name, value)
            else:
                self._vals[name] = value

        def __call__(self, audio: np.ndarray, sr: int, reset: bool = True) -> np.ndarray:
            arr = np.asarray(audio, dtype=np.float32)
            if self._noop:
                return arr.copy()
            # Simple band-selective downward dynamic attenuation simulation for active dynamic bands
            out = arr.astype(np.float64).copy()
            for i in range(1, 17):
                if not (self._vals[f"band_{i}_enabled"] and self._vals[f"band_{i}_dynamic"]):
                    continue
                fc = float(self._vals[f"band_{i}_frequency"])
                rng_db = float(self._vals[f"band_{i}_dynamic_range"])
                thr_db = float(self._vals[f"band_{i}_threshold"])
                if rng_db < 0.2:
                    continue
                lo = max(60.0, fc / 1.45)
                hi = min(0.45 * sr, fc * 1.45)
                sos = signal.butter(2, [lo, hi], btype="bandpass", fs=sr, output="sos")
                for ch in range(out.shape[0]):
                    band_sig = signal.sosfiltfilt(sos, out[ch])
                    win = max(16, round(sr * 0.02))
                    sq = np.convolve(band_sig**2, np.ones(win) / win, mode="same")
                    lvl_db = 10.0 * np.log10(np.maximum(sq, 1e-12))
                    over = np.maximum(lvl_db - thr_db, 0.0)
                    gr = np.minimum(over * 0.7, rng_db)
                    out[ch] = (out[ch] - band_sig) + band_sig * (10.0 ** (-gr / 20.0))
            return out.astype(np.float32)

    # 1. Slot assignment & stale state reset
    plug = _MockPQ()
    plug.band_5_enabled = True
    plug.band_5_dynamic = True
    _configure_persistent_q_bands(
        plug,
        hpf_hz=None,
        bands=[{"band": "presence", "freq_hz": 2600.0, "gain_db": 1.2, "q": 1.0}],
        dynamic_bands=[
            {"freq_hz": 280.0, "q": 1.35, "threshold_db": -28.0, "dynamic_range_db": 3.0, "attack_ms": 14.0, "release_ms": 120.0}
        ],
    )
    assert plug.band_1_enabled is True and plug.band_1_dynamic is False and plug.band_1_frequency == 2600.0
    assert plug.band_2_enabled is True and plug.band_2_dynamic is True and plug.band_2_frequency == 280.0
    assert plug.band_5_enabled is False and plug.band_5_dynamic is False

    # 2. When plugin provides zero improvement (noop), dynamic low-mid is dropped AND fallback static is restored
    sr = 44100
    v = _synth_voice(sr, dur_s=4.0, dynamic_swing_db=4.0)
    plug_noop = _MockPQ(noop_mode=True)
    fallback = [{"band": "chest_prox", "freq_hz": 190.0, "gain_db": -1.2, "q": 1.1}]
    _y, dyn_log = _calibrate_post_eq_dynamic_bands(
        plug_noop,
        v,
        v,
        sr,
        static_bands=[],
        dyn_specs=[
            {
                "kind": "lowmid_boom",
                "freq_hz": 260.0,
                "q": 1.35,
                "attack_ms": 14.0,
                "release_ms": 120.0,
                "ratio": 2.8,
                "knee_db": 8.0,
                "max_range_db": 3.0,
                "target_top20_atten_db": 2.0,
                "max_bottom50_atten_db": 0.5,
            }
        ],
        fallback_lowmid_static=fallback,
    )
    assert len(dyn_log) == 1
    assert dyn_log[0]["applied"] is False
    assert dyn_log[0]["dropped_reason"] == "no_safe_improvement"
    assert dyn_log[0].get("restored_fallback_static") is True
    # Restored static cut is configured onto band_1, and no dynamic band remains active
    assert plug_noop.band_1_enabled is True and plug_noop.band_1_dynamic is False
    assert plug_noop.band_1_frequency == 190.0 and plug_noop.band_1_gain == -1.2
    assert plug_noop.band_2_enabled is False

    # 3. hf_onset positive case: chain-exaggerated 4-7 kHz consonant bursts on top of dark vowels
    #    -> the 4.8 kHz dynamic band tames the onsets selectively and is adopted.
    rng_n = np.random.default_rng(7)
    dur_s = 6.0
    n = int(sr * dur_s)
    t = np.arange(n, dtype=np.float64) / sr
    vowel_src = np.zeros(n, dtype=np.float64)
    for k in range(1, 15):
        vowel_src += (1.0 / k**2.0) * np.sin(2.0 * np.pi * 220.0 * k * t + rng_n.uniform(0, 2 * np.pi))
    sos_burst = signal.butter(4, [4000.0, 7000.0], btype="bandpass", fs=sr, output="sos")
    burst_src = signal.sosfiltfilt(sos_burst, rng_n.standard_normal(n))
    burst_src /= np.sqrt(np.mean(burst_src**2))
    env_v = np.zeros(n)
    env_b = np.zeros(n)
    period, syl_len, fade_s, burst_len = 0.50, 0.40, 0.20, 0.030
    for s0 in np.arange(0.2, dur_s - 0.6, period):
        i0 = int(s0 * sr)
        i1 = i0 + int(syl_len * sr)
        k_ = np.arange(i1 - i0)
        env_v[i0:i1] = np.minimum(np.minimum(1.0, k_ / (0.004 * sr)), (i1 - i0 - k_) / (fade_s * sr))
        env_b[i0 : i0 + int(burst_len * sr)] = np.hanning(int(burst_len * sr))
    raw = 0.5 * vowel_src * env_v + 0.10 * burst_src * env_b
    chain = 0.5 * vowel_src * env_v + 0.30 * burst_src * env_b  # chain-exaggerated consonant attacks
    raw = (0.2 * raw / np.max(np.abs(raw))).astype(np.float32)
    chain = (0.2 * chain / np.max(np.abs(chain))).astype(np.float32)

    from mix_automation.v11.models import V11FeatureFlags

    d_hf = _stage4_diag(prox_dev=4.0, box_dev=2.0, onset_hf_p80=3.0)
    post_hf = _stage(build_chain_plan(d_hf, V11MacroIntent(), feature_flags=V11FeatureFlags()), "post_eq")
    hf_spec = post_hf.params["dynamic_bands"][1]
    assert hf_spec["kind"] == "hf_onset"
    plug_hf = _MockPQ()
    _y_hf, log_hf = _calibrate_post_eq_dynamic_bands(plug_hf, chain, raw, sr, static_bands=[], dyn_specs=[hf_spec])
    (hf_log,) = log_hf
    assert hf_log["chain_onset_gain_hf_before_db"] > 0.5
    assert hf_log["applied"] is True, hf_log
    assert hf_log["onset_3p5_8k_atten_db"] >= 0.35
    assert hf_log["vowel_atten_db"] <= 0.75 + 0.05
    assert hf_log["selectivity_ratio"] >= 1.4
    assert 0.9 <= hf_log["target_onset_atten_db"] <= 2.2
    assert hf_log["chain_onset_gain_hf_after_db"] < hf_log["chain_onset_gain_hf_before_db"]
    assert plug_hf.band_1_enabled is True and plug_hf.band_1_dynamic is True
    assert plug_hf.band_1_frequency == hf_spec["freq_hz"]
