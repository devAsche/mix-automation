"""v9 Fast 1-Variable Controlled A/B Slice Lab (25-30s high-contrast transition slices).

Replaces slow shotgun full-song bundling with disciplined single-variable ear verification:
  - Keeps the approved `v9.6.0` dry vocal tone 100% UNTOUCHED as the constant anchor.
  - Isolates each blending mechanism into its own loudness-matched (`-14 LUFS`) 25-30s clip:
      00: Baseline (`v9.6.0` sound)
      01: Warm Center-Intact Studio Depth Space ONLY (no bright Side splash)
      02: Vocal<->Backing Mid-Channel Bus Glue + Fine Formant Spectral Pocket ONLY
      03: Subtle Chorus Support Layer (Wide Warm Double + Chest Sub-Octave) ONLY
      04: Combined preview (01 + 02 + 03)
  - Supports real recorded harmony/choir buses (e.g., `心做し`) using pro differentiation rules
    (wider stereo, rounder highs, deeper room reverb so harmonies sit behind the lead inside the backing).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import librosa
import numpy as np
import soundfile as sf
from scipy import ndimage, signal

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import (
    configure_clean_plate_r2,
    configure_early_room_phoenix,
    configure_khs_dual_delay_spot,
    configure_softube_saturation,
    configure_softube_vca,
    set_vst3_param_strict,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import chain as v9_chain
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import V9Profile
from mix_automation.v9.plugin_slots import V9PluginRack

SR = 44100
EPS = 1e-12


def _read_stereo(path: Path) -> np.ndarray:
    a, _ = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.T
    return np.vstack([a, a]) if a.shape[0] == 1 else a


def _read_mono(path: Path) -> np.ndarray:
    a, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return np.mean(a, axis=1, dtype=np.float32)


def _write_wav(path: Path, stereo: np.ndarray, sr: int = SR) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    a = np.asarray(stereo, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a])
    sf.write(str(path), a.T, sr, subtype="PCM_24")


def _active_sample_mask(mono: np.ndarray, sr: int) -> np.ndarray:
    fm = v8_dsp.active_mask(mono, sr)
    n = len(mono)
    sm = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(fm):
        sm[idx * v8_dsp.HOP : min(n, idx * v8_dsp.HOP + v8_dsp.N_FFT)] = True
    return sm


def _rms_db(x: np.ndarray) -> float:
    return float(10.0 * np.log10(np.mean(x.astype(np.float64) ** 2) + 1e-18))


def _fit_stereo(x: np.ndarray, n: int) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim == 1:
        a = np.stack([a, a])
    if a.shape[1] >= n:
        return a[:, :n]
    return np.pad(a, ((0, 0), (0, n - a.shape[1])))


# ---- Mechanism 1: Warm Center-Intact Studio Depth Space (no bright Side splash!)


def build_warm_center_depth_sends(
    lead_dry: np.ndarray,
    sr: int,
    tempo_bpm: float,
    chorus_env: np.ndarray,
    *,
    is_ballad: bool = False,
) -> dict[str, np.ndarray]:
    """Warm acoustic room + plate + delay + subtle doubler with center depth INTACT.

    Key difference vs v9.6/v9.7:
      - Room keeps Center/Mid intact (0 dB Mid cut) and warm LPF (4.8 kHz) -> puts real
        front-to-back acoustic depth directly behind the dry center vocal!
      - Plate uses warm backing-matched LPF (5.2 kHz) and gentle Mid -1.5 dB + smooth 4.5 dB ducking
        instead of bright 10 kHz Side splash or near-silent -30 dB levels!
    """
    pmap = get_plugin_map()
    n = len(lead_dry)
    c_env = v8_chain.fit_len(np.asarray(chorus_env, np.float64), n)
    stereo_in = np.stack([lead_dry, lead_dry]).astype(np.float32)
    sm = _active_sample_mask(lead_dry, sr)
    c_mask = sm & (c_env > 0.5)
    cal_mask = c_mask if int(np.count_nonzero(c_mask)) >= sr else sm
    sends: dict[str, np.ndarray] = {}

    # 1. Warm Early Studio Room (PhoenixVerb) WITH Center/Mid INTACT!
    plug_r, _ = v8_chain.load_stage_plugin(pmap["phoenix_verb"])
    set_vst3_param_strict(plug_r, "bypass", False)
    configure_early_room_phoenix(
        plug_r, size_m=9.5 if is_ballad else 8.0, rvb_time=0.68 if is_ballad else 0.52, predelay_ms=15.0
    )
    room_env = (10.0 ** ((-2.0 * (1.0 - c_env)) / 20.0)).astype(np.float32)
    r_raw = v8_chain.run_plugin(plug_r, (stereo_in * room_env[None, :]).astype(np.float32), sr)
    r_filt = v8_dsp.butter_filter(
        v8_dsp.butter_filter(r_raw, sr, "highpass", 200.0), sr, "lowpass", 4800.0
    )
    # Center depth stays INTACT (Mid = 0 dB)! Target -14.5 dB rel dry in chorus
    r_cal, _, _ = v9_chain._calibrate_wet_return_fader_db(
        r_filt, lead_dry, cal_mask, -13.8 if is_ballad else -14.5
    )

    # 2. Warm Lush Plate (Exponential R2, warm 5.2 kHz LPF, gentle Mid -1.5 dB -> cohesive depth!)
    plug_p, _ = v8_chain.load_stage_plugin(pmap["exponential_r2"])
    configure_clean_plate_r2(
        plug_p,
        rvb_time=1.85 if is_ballad else 1.40,
        predelay_ms=34.0 if is_ballad else 42.0,
        lpf_hz=5200.0,
    )
    plate_env = (10.0 ** ((-3.0 * (1.0 - c_env)) / 20.0)).astype(np.float32)
    p_raw = v8_chain.run_plugin(plug_p, (stereo_in * plate_env[None, :]).astype(np.float32), sr)
    p_filt = v8_dsp.butter_filter(
        v8_dsp.butter_filter(p_raw, sr, "highpass", 300.0), sr, "lowpass", 5200.0
    )
    p_filt = v9_chain._apply_mid_cut_stereo(p_filt, -1.5)
    p_cal, _, _ = v9_chain._calibrate_wet_return_fader_db(
        p_filt, lead_dry, cal_mask, -14.0 if is_ballad else -15.5
    )

    # 3. Warm Beat-Locked Stereo Delay (380 Hz - 4.2 kHz)
    note_s, _ = v8_chain.delay_note_s(tempo_bpm, start="1/8" if is_ballad else "1/16")
    delay_ms = float(np.clip(float(note_s) * 1000.0, 80.0, 750.0))
    plug_d, _ = v8_chain.load_stage_plugin(pmap["khs_dual_delay"])
    configure_khs_dual_delay_spot(
        plug_d, delay_ms=delay_ms, feedback=24.0 if is_ballad else 18.0, spread=80.0, duck=30.0, mix_pct=100.0
    )
    d_env = (10.0 ** ((-4.0 * (1.0 - c_env)) / 20.0)).astype(np.float32)
    d_raw = v8_chain.run_plugin(plug_d, (stereo_in * d_env[None, :]).astype(np.float32), sr)
    d_filt = v8_dsp.butter_filter(
        v8_dsp.butter_filter(d_raw, sr, "highpass", 380.0), sr, "lowpass", 4200.0
    )
    d_filt = v9_chain._apply_mid_cut_stereo(d_filt, -2.5)
    d_cal, _, _ = v9_chain._calibrate_wet_return_fader_db(
        d_filt, lead_dry, cal_mask, -18.5 if is_ballad else -19.0
    )

    # 4. Warm Zero-Mid Doubler (220 Hz - 5.5 kHz ONLY -> warm chorus width, zero HF clash!)
    plug_w, _ = v8_chain.load_stage_plugin(pmap["vocal_doubler"])
    set_vst3_param_strict(plug_w, "bypass", False)
    set_vst3_param_strict(plug_w, "effect_only", True)
    set_vst3_param_strict(plug_w, "amount", 100.0)
    set_vst3_param_strict(plug_w, "separation", 100.0)
    w_env = (10.0 ** ((-6.5 * (1.0 - c_env)) / 20.0)).astype(np.float32)
    w_raw = v8_chain.run_plugin(plug_w, (stereo_in * w_env[None, :]).astype(np.float32), sr)
    w_filt = v8_dsp.doubler_post(w_raw, sr, center_db=-18.0, lpf_hz=5500.0)
    w_filt = v8_dsp.butter_filter(w_filt, sr, "highpass", 220.0).astype(np.float32)
    w_cal, _, _ = v9_chain._calibrate_wet_return_fader_db(
        w_filt, lead_dry, cal_mask, -16.5 if is_ballad else -14.5
    )

    # Gentle, natural ducking (Room barely ducked so acoustic room cushion stays present while singing!)
    act, thr = v8_dsp.p56_threshold_db(lead_dry, sr)
    g_room = v8_dsp.duck_gain(lead_dry, sr, 1.8, thr, act - thr, attack_ms=12.0, release_ms=140.0)
    g_plate = v8_dsp.duck_gain(lead_dry, sr, 4.2, thr, act - thr, attack_ms=10.0, release_ms=160.0)
    g_delay = v8_dsp.duck_gain(lead_dry, sr, 5.2, thr, act - thr, attack_ms=8.0, release_ms=150.0)

    sends["doubler"] = w_cal
    sends["room"] = (r_cal * g_room[:n].astype(np.float32)).astype(np.float32)
    sends["plate"] = (p_cal * g_plate[:n].astype(np.float32)).astype(np.float32)
    sends["delay"] = (d_cal * g_delay[:n].astype(np.float32)).astype(np.float32)
    return sends


# ---- Mechanism 2: Fine Formant Mid-Only Spectral Pocket + Shared Room + 2mix Mid Bus Glue


def formant_mid_spectral_pocket(
    inst_stereo: np.ndarray,
    vocal_mono: np.ndarray,
    sr: int,
    *,
    max_db: float = 2.6,
    chorus_env: np.ndarray | None = None,
    verse_scale: float = 0.45,
) -> np.ndarray:
    """Fine STFT formant-tracking Mid-only spectral unmasking (220 Hz - 4.2 kHz, Side 100% untouched).

    Unlike broad 2-band unmasking, this carves ONLY the specific frequency bins where the vocal
    formants actually collide with the backing Mid channel, creating a glove-fit acoustic seat.
    """
    inst = np.asarray(inst_stereo, dtype=np.float64)
    n = inst.shape[1]
    key = np.zeros(n, dtype=np.float64)
    v = np.asarray(vocal_mono, dtype=np.float64)[:n]
    key[: len(v)] = v

    mid = 0.5 * (inst[0] + inst[1])
    side = 0.5 * (inst[0] - inst[1])

    nfft, hop = 2048, 512
    win = np.sqrt(signal.get_window("hann", nfft, fftbins=True))
    kw = {"fs": sr, "window": win, "nperseg": nfft, "noverlap": nfft - hop, "boundary": "zeros", "padded": True}
    freqs, times, z_m = signal.stft(mid, **kw)
    _, _, z_k = signal.stft(key, **kw)
    p_m = np.abs(z_m) ** 2
    p_k = np.abs(z_k) ** 2

    # Smooth spectra across ~3 adjacent frequency bins (~65 Hz) for smooth musical carving
    p_k_sm = ndimage.uniform_filter1d(p_k, size=3, axis=0, mode="nearest")
    p_m_sm = ndimage.uniform_filter1d(p_m, size=3, axis=0, mode="nearest")

    # Smooth frequency mask 220 Hz - 4.2 kHz (tapered gently so no ringing)
    lf = np.log2(np.maximum(freqs, 1.0))
    up = 0.5 - 0.5 * np.cos(np.pi * np.clip((lf - (np.log2(220.0) - 0.35)) / 0.35, 0.0, 1.0))
    dn = 0.5 + 0.5 * np.cos(np.pi * np.clip((lf - np.log2(4200.0)) / 0.35, 0.0, 1.0))
    band_w = up * dn

    if chorus_env is not None:
        c = v8_chain.fit_len(np.asarray(chorus_env, np.float64), n)
        c_idx = np.clip(np.round(times * sr).astype(int), 0, n - 1)
        sec_mult = verse_scale + (1.0 - verse_scale) * np.clip(c[c_idx], 0.0, 1.0)
    else:
        sec_mult = np.ones(len(times), dtype=np.float64)

    key_tot_db = 10.0 * np.log10(np.sum(p_k, axis=0) + EPS)
    key_on = key_tot_db > (float(np.max(key_tot_db)) - 42.0)

    # Bin-by-bin vocal-to-mid ratio -> carve where vocal bin rises close to/above backing Mid bin
    ratio_db = 10.0 * np.log10((p_k_sm + EPS) / (p_m_sm + EPS))
    t = np.clip((ratio_db - (-12.0)) / 14.0, 0.0, 1.0)
    raw_gr = t * band_w[:, None] * float(max_db) * sec_mult[None, :]
    raw_gr = np.where(key_on[None, :], raw_gr, 0.0)

    # Fast attack / smooth musical release across time frames
    gr_sm = ndimage.uniform_filter1d(raw_gr, size=5, axis=1, mode="nearest")
    gr_sm = np.minimum(gr_sm, float(max_db))

    g = 10.0 ** (-gr_sm / 20.0)
    ikw = {k: val for k, val in kw.items() if k not in ("boundary", "padded")}
    _, mid_out = signal.istft(z_m * g, **ikw, boundary=True)
    mid_out = mid_out[:n]
    return np.stack([mid_out + side, mid_out - side]).astype(np.float32)


def add_shared_backing_room_glue(inst_stereo: np.ndarray, sr: int, level_db: float = -23.0) -> np.ndarray:
    """Blend a subtle warm touch of the backing Mid into the same short PhoenixVerb room."""
    pmap = get_plugin_map()
    n = inst_stereo.shape[1]
    mid = 0.5 * (inst_stereo[0] + inst_stereo[1])
    mid_bp = v8_dsp.butter_filter(
        v8_dsp.butter_filter(mid, sr, "highpass", 220.0), sr, "lowpass", 4200.0
    )
    plug_r, _ = v8_chain.load_stage_plugin(pmap["phoenix_verb"])
    set_vst3_param_strict(plug_r, "bypass", False)
    configure_early_room_phoenix(plug_r, size_m=8.0, rvb_time=0.52, predelay_ms=15.0)
    r_wet = v8_chain.run_plugin(plug_r, np.stack([mid_bp, mid_bp]).astype(np.float32), sr)
    r_wet = v8_dsp.butter_filter(
        v8_dsp.butter_filter(r_wet, sr, "highpass", 220.0), sr, "lowpass", 4500.0
    )
    # Match to exact level_db below inst_stereo RMS
    inst_rms = float(np.sqrt(np.mean(inst_stereo.astype(np.float64) ** 2) + 1e-18))
    wet_rms = float(np.sqrt(np.mean(r_wet.astype(np.float64) ** 2) + 1e-18))
    g = (inst_rms / max(wet_rms, 1e-12)) * (10.0 ** (level_db / 20.0))
    return (inst_stereo.astype(np.float64) + r_wet[:, :n].astype(np.float64) * g).astype(np.float32)


# ---- Mechanism 3: Subtle Chorus Vocal Layering (for solo-lead tracks like Eva)


def build_subtle_chorus_support_layer(
    lead_dry: np.ndarray,
    sr: int,
    chorus_env: np.ndarray,
    *,
    double_rel_db: float = -13.5,
    sub_oct_rel_db: float = -18.0,
) -> np.ndarray:
    """Create a clean, warm Chorus-only support layer without touching the dry lead tone.

    Components:
      1. Wide Micro-Pitch Stereo Double (-8 / +8 cents, 13 / 20 ms Haas, 240 Hz - 4.5 kHz, Mid -20 dB)
      2. Warm Chest Sub-Octave Foundation (-12 st, strictly 160-850 Hz chest band + soft room)
    """
    pmap = get_plugin_map()
    n = len(lead_dry)
    c_env = v8_chain.fit_len(np.asarray(chorus_env, np.float64), n)
    sm = _active_sample_mask(lead_dry, sr)
    c_mask = sm & (c_env > 0.5)
    cal_mask = c_mask if int(np.count_nonzero(c_mask)) >= sr else sm

    # 1. Warm Micro-Pitch Stereo Double (pure Side support in Chorus)
    x_f = np.asarray(lead_dry, dtype=np.float32)
    l_shift = librosa.effects.pitch_shift(x_f, sr=sr, n_steps=-0.08, bins_per_octave=12)
    r_shift = librosa.effects.pitch_shift(x_f, sr=sr, n_steps=+0.08, bins_per_octave=12)
    d_l = round(0.013 * sr)
    d_r = round(0.020 * sr)
    l_del = np.pad(l_shift, (d_l, 0))[:n]
    r_del = np.pad(r_shift, (d_r, 0))[:n]
    dbl = np.stack([l_del, r_del]).astype(np.float32)
    dbl = v8_dsp.butter_filter(v8_dsp.butter_filter(dbl, sr, "highpass", 240.0), sr, "lowpass", 4500.0)
    dbl = v9_chain._apply_mid_cut_stereo(dbl, -20.0)
    dbl, _, _ = v9_chain._calibrate_wet_return_fader_db(dbl, lead_dry, cal_mask, double_rel_db)
    dbl = (dbl.astype(np.float64) * c_env[None, :]).astype(np.float32)

    # 2. Warm Chest Sub-Octave (-12 st, strictly 160-850 Hz chest band + soft room)
    sub_raw = librosa.effects.pitch_shift(x_f, sr=sr, n_steps=-12.0, bins_per_octave=12)[:n]
    sub_bp = v8_dsp.butter_filter(
        v8_dsp.butter_filter(sub_raw, sr, "highpass", 160.0), sr, "lowpass", 850.0
    )
    sub_st = np.stack([sub_bp, sub_bp]).astype(np.float32)
    plug_r, _ = v8_chain.load_stage_plugin(pmap["phoenix_verb"])
    set_vst3_param_strict(plug_r, "bypass", False)
    configure_early_room_phoenix(plug_r, size_m=8.0, rvb_time=0.55, predelay_ms=14.0)
    sub_room = v8_chain.run_plugin(plug_r, sub_st, sr)[:, :n]
    sub_mix = (sub_st.astype(np.float64) * 0.72 + sub_room.astype(np.float64) * 0.45).astype(np.float32)
    sub_cal, _, _ = v9_chain._calibrate_wet_return_fader_db(sub_mix, lead_dry, cal_mask, sub_oct_rel_db)
    sub_cal = (sub_cal.astype(np.float64) * c_env[None, :]).astype(np.float32)

    return (dbl.astype(np.float64) + sub_cal.astype(np.float64)).astype(np.float32)


# ---- Real Recorded Harmony & Choir Bus (SLEEP FREAKS Pro Architecture)


def process_recorded_harmony_bus(
    harmonies_stereo: np.ndarray | None,
    choir_stereo: np.ndarray | None,
    lead_dry: np.ndarray,
    sr: int,
    *,
    harm_rel_db: float = -7.8,
    choir_rel_db: float = -10.5,
) -> np.ndarray:
    """Process real recorded harmony & choir stems so they nestle behind Lead and inside Backing.

    Follows verified pro Utattemita rules (SLEEP FREAKS / Studio One):
      1. Smooth compression (VCA 3.5 dB GR) so harmonies never poke out over the Lead.
      2. Differentiated EQ: 260 Hz HPF + 4.8 kHz LPF + -1.8 dB @ 2.4 kHz (rounder than Lead!).
      3. Wide stereo separation (Mid -5 dB) leaving Center clear for the Lead vocal.
      4. Deeper warm PhoenixVerb Room + Exponential R2 Plate (-8.5 dB wet) pushing harmonies
         cleanly into the backing's acoustic space behind the main vocal!
    """
    pmap = get_plugin_map()
    n = len(lead_dry)
    out = np.zeros((2, n), dtype=np.float64)
    lead_sm = _active_sample_mask(lead_dry, sr)
    lead_rms = float(np.sqrt(np.mean(lead_dry[lead_sm].astype(np.float64) ** 2) + 1e-18))

    def _stage_bus(bus_st: np.ndarray, rel_db: float, mid_cut: float, room_wet_db: float) -> np.ndarray:
        x = _fit_stereo(bus_st, n)
        bm = _active_sample_mask(x.mean(axis=0), sr)
        if int(np.count_nonzero(bm)) < sr // 4:
            return np.zeros((2, n), dtype=np.float32)

        # Normalize working level to -18 dBFS active
        cur_rms = float(np.sqrt(np.mean(x[:, bm].astype(np.float64) ** 2) + 1e-18))
        x_w = (x * (10.0 ** ((-18.0 - (20.0 * np.log10(cur_rms + 1e-18))) / 20.0))).astype(np.float32)

        # Smooth VCA compression (3.5 dB GR)
        plug_vca, _ = v8_chain.load_stage_plugin(pmap["vca_compressor"])
        configure_softube_vca(
            plug_vca, threshold_db=-24.0, ratio=3.0, attack_norm=0.45, release_norm=0.55, sc_hpf_hz=150.0, output_db=2.5, dry_wet=100.0
        )
        y = v8_chain.run_plugin(plug_vca, x_w, sr)[:, :n]

        # Differentiated EQ: rounder highs (4.8 kHz LPF), clean bottom (260 Hz HPF), carve Lead 2.4 kHz pocket
        y = v8_dsp.butter_filter(v8_dsp.butter_filter(y, sr, "highpass", 260.0), sr, "lowpass", 4800.0)
        y = v9_dsp.apply_punch_peaking_eq(y, sr, gain_db=-1.8, freq_hz=2400.0, q=1.0)
        y = v9_chain._apply_mid_cut_stereo(y, mid_cut)

        # Deeper warm Room + Plate so harmonies sit inside the backing behind the Lead
        plug_r, _ = v8_chain.load_stage_plugin(pmap["phoenix_verb"])
        set_vst3_param_strict(plug_r, "bypass", False)
        configure_early_room_phoenix(plug_r, size_m=10.5, rvb_time=0.85, predelay_ms=10.0)
        r_w = v8_chain.run_plugin(plug_r, y, sr)[:, :n]
        r_w = v8_dsp.butter_filter(v8_dsp.butter_filter(r_w, sr, "highpass", 240.0), sr, "lowpass", 4500.0)

        # Match wet room to room_wet_db relative to harmony bus
        y_rms = float(np.sqrt(np.mean(y[:, bm].astype(np.float64) ** 2) + 1e-18))
        rw_rms = float(np.sqrt(np.mean(r_w[:, bm].astype(np.float64) ** 2) + 1e-18))
        y_wet = y.astype(np.float64) + r_w.astype(np.float64) * ((y_rms / max(rw_rms, 1e-12)) * (10.0 ** (room_wet_db / 20.0)))

        # Place at exact `rel_db` below Lead active RMS (measured on overlapping active frames)
        both = bm & lead_sm
        ref_m = both if int(np.count_nonzero(both)) >= sr // 4 else bm
        l_ref = float(np.sqrt(np.mean(lead_dry[ref_m].astype(np.float64) ** 2) + 1e-18)) if np.any(ref_m) else lead_rms
        h_ref = float(np.sqrt(np.mean(y_wet[:, ref_m] ** 2) + 1e-18))
        g = (l_ref / max(h_ref, 1e-12)) * (10.0 ** (rel_db / 20.0))
        return (y_wet * g).astype(np.float32)

    if harmonies_stereo is not None:
        out += _stage_bus(harmonies_stereo, harm_rel_db, mid_cut=-4.5, room_wet_db=-8.5)
    if choir_stereo is not None:
        out += _stage_bus(choir_stereo, choir_rel_db, mid_cut=-6.5, room_wet_db=-7.5)
    return out.astype(np.float32)


# ---- Fast Slice Master (with optional 2mix M/S Mid-Channel Glue!)


def master_slice_variant(
    vb_stereo: np.ndarray,
    inst_stereo: np.ndarray,
    lead_mono: np.ndarray,
    sr: int,
    profile: V9Profile,
    *,
    target_kvi_lu: float = 1.58,
    enable_ms_mid_glue: bool = False,
) -> tuple[np.ndarray, dict[str, Any]]:
    """Place vocal bus at exact `target_kvi_lu` and master with optional M/S center glue -> -14 LUFS."""
    pmap = get_plugin_map()
    n = min(vb_stereo.shape[1], inst_stereo.shape[1], len(lead_mono))
    vb = vb_stereo[:, :n].astype(np.float64)
    inst = inst_stereo[:, :n].astype(np.float64)
    fmask = v8_dsp.active_mask(lead_mono[:n], sr)

    gain_db, _bal = v9_chain.solve_vocal_balance_gain_db(
        vb, inst, sr, target_lu=target_kvi_lu, active_frame_mask=fmask
    )
    vb_placed = vb * (10.0 ** (gain_db / 20.0))
    mix_in = (inst + vb_placed).astype(np.float32)

    # Work level -14 LUFS
    lm = v8_dsp.integrated_lufs(mix_in, sr)
    x = (mix_in * (10.0 ** ((-14.0 - lm) / 20.0))).astype(np.float32)

    # Master saturation (same as v9.6.0)
    plug_sat, _ = v8_chain.load_stage_plugin(pmap["saturation_knob"])
    configure_softube_saturation(plug_sat, amount=profile.master_sat_amount, sat_type=v9_chain.MASTER_SAT_TYPE)
    x = v8_chain.run_plugin(plug_sat, x, sr)[:, :n]

    ms_gr = 0.0
    if enable_ms_mid_glue:
        # Calibrate Mid-only bus glue cleanly to ~2.0 dB GR (never over-squash Mid!) while Side stays 100% open
        mid_rms_db = _rms_db(0.5 * (x[0] + x[1]))
        cal_ms = v8_dsp.calibrate(
            lambda thr: v8_dsp.ms_compress(x, sr, thr_db=float(thr), ratio=2.0, attack_ms=14.0, release_ms=95.0),
            lambda res: float(res[1].get("mean_gr_db", 0.0)),
            2.0,
            mid_rms_db - 10.0,
            mid_rms_db + 10.0,
            iters=5,
            tol=0.2,
        )
        x = cal_ms.audio[0].astype(np.float32)
        ms_gr = float(cal_ms.measured)

    # Parallel VCA Glue (same as v9.6.0)
    plug_vca, _ = v8_chain.load_stage_plugin(pmap["vca_compressor"])
    configure_softube_vca(plug_vca, threshold_db=-21.0, dry_wet=profile.master_glue_wet * 100.0, **v9_chain.MASTER_GLUE_KW)
    x = v8_chain.run_plugin(plug_vca, x, sr)[:, :n]

    # Wave Breaker to ~-9.0 LUFS then exact -14.0 LUFS listening normalization
    plug_wb, _ = v8_chain.load_stage_plugin(pmap["wave_breaker"])
    set_vst3_param_strict(plug_wb, "bypass", False)
    set_vst3_param_strict(plug_wb, "threshold_db", v9_chain.MASTER_LIMITER_THRESHOLD_DB)
    lg = v8_dsp.integrated_lufs(x, sr)
    pre = -9.0 - lg
    out = x
    for _ in range(3):
        out = v8_chain.run_plugin(plug_wb, (x * (10.0 ** (pre / 20.0))).astype(np.float32), sr)[:, :n]
        lv = v8_dsp.integrated_lufs(out, sr)
        if abs(lv - (-9.0)) <= 0.18:
            break
        pre += -9.0 - lv

    out_norm = v9_dsp.normalize_lufs_for_listening(out, sr, target_lufs=-14.0)
    bal_after = v9_dsp.compute_competing_balance_db(vb_placed, inst, sr, fmask)
    return out_norm, {
        "k_vi_lu": bal_after["k_vi_lu"],
        "comp_band_vi_db": bal_after["comp_band_vi_db"],
        "vocal_side_mid_db": bal_after["vocal_side_mid_db"],
        "ms_mid_glue_gr_db": round(ms_gr, 2),
        "applied_gain_db": round(gain_db, 2),
    }


def run_eva_slice_lab(
    v96_dir: Path,
    out_dir: Path,
    *,
    t0_s: float = 51.0,
    t1_s: float = 77.5,
) -> dict[str, Any]:
    """Run strictly 1-variable controlled A/B lab on Eva (B-melo -> Chorus1) using untouched v9.6.0 vocal tone."""
    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    rep = json.loads((v96_dir / "mix_report.json").read_text(encoding="utf-8"))
    tempo_bpm = float(rep.get("tempo_bpm", 142.86))
    profile = V9Profile()

    s0, s1 = round(t0_s * SR), round(t1_s * SR)
    lead_dry_full = _read_mono(v96_dir / "stems/lead_dry.wav")
    inst_work_full = _read_stereo(v96_dir / "stems/inst_work.wav")
    inst_unm_full = _read_stereo(v96_dir / "stems/inst_unmasked.wav")
    mst96_full = _read_stereo(v96_dir / "エバ_v9_6_0_Master.wav")

    lead_dry = lead_dry_full[s0:s1]
    inst_work = inst_work_full[:, s0:s1]
    inst_unm = inst_unm_full[:, s0:s1]
    n = len(lead_dry)

    # Exact v9.6.0 wet stems on this slice
    wets_96: dict[str, np.ndarray] = {}
    for k in ("doubler", "room", "plate", "delay"):
        wp = v96_dir / f"stems/wet_{k}.wav"
        if wp.exists():
            wets_96[k] = _read_stereo(wp)[:, s0:s1]
    vb_96 = v8_chain.vocal_bus(lead_dry, wets_96, n).astype(np.float32)

    # Smooth B-melo -> Chorus1 envelope (Chorus1 starts at 60.9s -> 9.9s into slice)
    t_arr = np.arange(n, dtype=np.float64) / SR + t0_s
    chorus_env = np.clip((t_arr - 60.5) / 0.6, 0.0, 1.0).astype(np.float32)

    # Exact baseline kVI of v9.6.0 on this slice so ALL variants sit at the EXACT same loudness distance!
    fmask = v8_dsp.active_mask(lead_dry, SR)
    base_bal = v9_dsp.compute_competing_balance_db(vb_96, inst_unm, SR, fmask)
    anchor_kvi = float(base_bal["k_vi_lu"])

    results: dict[str, Any] = {
        "song": "エバ",
        "slice_s": [t0_s, t1_s],
        "anchor_kvi_lu": round(anchor_kvi, 3),
        "variants": {},
    }

    with v8_chain.plugin_cache():
        # 00: Exact v9.6.0 baseline (from rendered master, loudness-matched -14 LUFS)
        m00 = v9_dsp.normalize_lufs_for_listening(mst96_full[:, s0:s1], SR, target_lufs=-14.0)
        p00 = out_dir / "00_Eva_Base_v9_6_0_-14LUFS.wav"
        _write_wav(p00, m00, SR)
        results["variants"]["00_Base_v9_6_0"] = {"wav": str(p00), **base_bal}

        # 01: Warm Center-Intact Studio Depth Space ONLY (dry lead & inst 100% identical to v9.6.0!)
        wets_warm = build_warm_center_depth_sends(lead_dry, SR, tempo_bpm, chorus_env, is_ballad=False)
        vb_01 = v8_chain.vocal_bus(lead_dry, wets_warm, n).astype(np.float32)
        m01, st01 = master_slice_variant(vb_01, inst_unm, lead_dry, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=False)
        p01 = out_dir / "01_Eva_Space_WarmCenterDepth_ONLY_-14LUFS.wav"
        _write_wav(p01, m01, SR)
        results["variants"]["01_Space_WarmCenterDepth_ONLY"] = {"wav": str(p01), **st01}

        # 02: Mid-Channel Bus Glue + Fine Formant Spectral Pocket + Shared Room ONLY (dry lead & v9.6.0 space identical!)
        inst_pocket = formant_mid_spectral_pocket(inst_work, lead_dry, SR, max_db=2.6, chorus_env=chorus_env)
        inst_shared = add_shared_backing_room_glue(inst_pocket, SR, level_db=-23.0)
        m02, st02 = master_slice_variant(vb_96, inst_shared, lead_dry, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=True)
        p02 = out_dir / "02_Eva_MidGlue_SpectralPocket_ONLY_-14LUFS.wav"
        _write_wav(p02, m02, SR)
        results["variants"]["02_MidGlue_SpectralPocket_ONLY"] = {"wav": str(p02), **st02}

        # 03: Subtle Chorus Support Layer ONLY (Wide Warm Double + Chest Sub-Octave behind Chorus!)
        layer_chorus = build_subtle_chorus_support_layer(lead_dry, SR, chorus_env)
        vb_03 = (vb_96.astype(np.float64) + layer_chorus.astype(np.float64)).astype(np.float32)
        m03, st03 = master_slice_variant(vb_03, inst_unm, lead_dry, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=False)
        p03 = out_dir / "03_Eva_ChorusLayer_SubtleSupport_ONLY_-14LUFS.wav"
        _write_wav(p03, m03, SR)
        results["variants"]["03_ChorusLayer_SubtleSupport_ONLY"] = {"wav": str(p03), **st03}

        # 04: Combined Preview (01 + 02 + 03, still keeping v9.6.0 vocal tone 100% untouched!)
        vb_04 = (vb_01.astype(np.float64) + layer_chorus.astype(np.float64)).astype(np.float32)
        m04, st04 = master_slice_variant(vb_04, inst_shared, lead_dry, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=True)
        p04 = out_dir / "04_Eva_Combo_Space_MidGlue_Layer_-14LUFS.wav"
        _write_wav(p04, m04, SR)
        results["variants"]["04_Combo_Space_MidGlue_Layer"] = {"wav": str(p04), **st04}

    results["elapsed_s"] = round(time.time() - t_start, 1)
    (out_dir / "slice_lab_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results


def run_kokoronashi_slice_lab(
    song_folder: Path,
    out_dir: Path,
    *,
    t0_s: float = 193.0,
    t1_s: float = 223.0,
) -> dict[str, Any]:
    """Run controlled A/B lab on Kokoronashi climax (quiet bridge -> full real-harmony chorus!)."""
    from mix_automation.io.audio_loader import consolidate_vocal_stem_folder, load_audio
    from mix_automation.pipeline import discover_song_assets
    from mix_automation.v8.engine import estimate_tempo_bpm
    from mix_automation.v8.sections import build_section_map_from_spans

    t_start = time.time()
    out_dir.mkdir(parents=True, exist_ok=True)
    assets = discover_song_assets(song_folder)
    stems = consolidate_vocal_stem_folder(list(assets["stems"]), target_sr=SR)
    inst_full, _ = load_audio(Path(assets["inst"]), target_sr=SR, mono=False)
    inst_full = _fit_stereo(inst_full, len(stems.lead_mono))
    tempo_bpm, _ = estimate_tempo_bpm(inst_full, SR)

    s0, s1 = round(t0_s * SR), round(t1_s * SR)
    lead_raw = stems.lead_mono[s0:s1].astype(np.float32)
    inst_raw = inst_full[:, s0:s1].astype(np.float32)
    harm_raw = None if stems.main_harmonies_stereo_bus is None else stems.main_harmonies_stereo_bus[:, s0:s1].astype(np.float32)
    choir_raw = None if stems.choir_stereo_bus is None else stems.choir_stereo_bus[:, s0:s1].astype(np.float32)
    n = len(lead_raw)

    profile = V9Profile()
    rack = V9PluginRack(resonance_tamer="none")  # Fast clean slice (~25s!)
    log = v8_chain.StageLog()
    results: dict[str, Any] = {
        "song": song_folder.name,
        "slice_s": [t0_s, t1_s],
        "stem_roles_summary": stems.stem_roles_summary,
        "variants": {},
    }

    with v8_chain.plugin_cache():
        inst_work = v8_chain.prepare_inst(inst_raw, SR, log)
        lead_clean, _ = v9_chain.v9_lead_clean(lead_raw, SR, log)
        # Bridge quiet (0..4.5s) -> Final Climax Chorus (4.5..30.0s)
        smap = build_section_map_from_spans(
            lead_clean, SR, tempo_bpm, [(0.0, 4.5, "01_Quiet_Bridge_Verse"), (4.5, n / SR, "02_Chorus")]
        )
        lead_front, mask, _ = v9_chain.v9_lead_micro_level(lead_clean, smap, SR, profile, log)
        lead_base, _, _, _, sec_bundle = v9_chain.v9_lead_sculpt_and_comp(
            lead_front, mask, inst_work, smap, SR, tempo_bpm, profile, log, rack=rack, collector=None
        )
        lead_dry = sec_bundle.get("lead_dry_only", lead_base)
        inst_unm, _ = v9_dsp.adaptive_mid_unmask(
            inst_work, lead_base, SR, max_db=profile.inst_unmask_max_db, chorus_env=smap.chorus_env
        )
        space_plan = v9_dsp.analyze_backing_space(inst_work, SR, tempo_bpm, profile=profile)
        wets_base = v9_chain.v9_build_sends(
            lead_dry, SR, space_plan, profile, smap, log, rack=rack, collector=None, role_envs=sec_bundle.get("role_envs")
        )
        vb_lead_only = v8_chain.vocal_bus(lead_base, wets_base, n).astype(np.float32)
        anchor_kvi = float(space_plan.vocal_target_offset_lu)

        # 00: Lead Only (v9.6.1 clean tone + standard space, NO real harmonies)
        m00, st00 = master_slice_variant(vb_lead_only, inst_unm, lead_base, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=False)
        p00 = out_dir / "00_Kokoronashi_LeadOnly_v9_6_1_-14LUFS.wav"
        _write_wav(p00, m00, SR)
        results["variants"]["00_LeadOnly_v9_6_1"] = {"wav": str(p00), **st00}

        # 01: + Real Recorded Harmonies & Choir (SLEEP FREAKS differentiation!) ONLY
        harm_bus = process_recorded_harmony_bus(harm_raw, choir_raw, lead_dry, SR)
        vb_01 = (vb_lead_only.astype(np.float64) + harm_bus.astype(np.float64)).astype(np.float32)
        m01, st01 = master_slice_variant(vb_01, inst_unm, lead_base, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=False)
        p01 = out_dir / "01_Kokoronashi_PlusRealHarmonies_ONLY_-14LUFS.wav"
        _write_wav(p01, m01, SR)
        results["variants"]["01_PlusRealHarmonies_ONLY"] = {"wav": str(p01), **st01}

        # 02: Real Harmonies + Warm Center-Intact Depth Space + Mid Bus Glue
        wets_warm = build_warm_center_depth_sends(lead_dry, SR, tempo_bpm, smap.chorus_env, is_ballad=True)
        vb_warm = v8_chain.vocal_bus(lead_base, wets_warm, n).astype(np.float64) + harm_bus.astype(np.float64)
        inst_pocket = formant_mid_spectral_pocket(inst_work, lead_base, SR, max_db=2.4, chorus_env=smap.chorus_env)
        inst_shared = add_shared_backing_room_glue(inst_pocket, SR, level_db=-22.5)
        m02, st02 = master_slice_variant(vb_warm.astype(np.float32), inst_shared, lead_base, SR, profile, target_kvi_lu=anchor_kvi, enable_ms_mid_glue=True)
        p02 = out_dir / "02_Kokoronashi_RealHarmonies_WarmDepth_MidGlue_-14LUFS.wav"
        _write_wav(p02, m02, SR)
        results["variants"]["02_RealHarmonies_WarmDepth_MidGlue"] = {"wav": str(p02), **st02}

    results["elapsed_s"] = round(time.time() - t_start, 1)
    (out_dir / "slice_lab_report.json").write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")
    return results
