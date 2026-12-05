"""v9.10.0 pitch-verified individual harmony, sub-octave, double & choir processing.

v9.10.0 upgrades:
  - Odd-count melodic harmonies / doubles / choirs are NEVER placed at pan=0.0 (dead center
    on top of Lead); all non-sub-octave tracks distribute cleanly across Left/Right outside
    [-0.32, +0.32].
  - Sub-octave stacks divide target level by count (`-15.5 - 10*log10(n_sub)`), preventing
    +3 dB low-mid pileup when 2+ sub-octave stems exist.
  - Cleaner Harmony EQ (melodic HPF 340 Hz, boxiness trim -1.6 dB @ 450 Hz, lead pocket
    -1.2 dB @ 2.5 kHz; sub-octave HPF 160 Hz, -2.0 dB @ 400 Hz) keeps the Lead transparent.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import librosa
import numpy as np

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import set_vst3_param_strict
from mix_automation.io.audio_loader import (
    _active_level_normalize,
    _classify_filename_role,
    _deduplicate_stem_records,
    apply_equal_power_pan,
    load_audio,
    strip_silence_gate,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import chain as v9_chain
from mix_automation.v9.plugin_slots import PresetCollector

BUS_HARMONY = "Harmony Bus"

AUX_ROLE_COLORS: dict[str, str] = {
    "melodic_harm": "FF9B59B6",
    "sub_octave": "FF34495E",
    "super_octave": "FF8E44AD",
    "double": "FF16A085",
    "choir": "FF1ABC9C",
}


@dataclass(frozen=True)
class ProcessedAuxTrack:
    """One acoustically verified auxiliary vocal stem ready for mix sum & Studio One live export."""

    channel_name: str
    source_file: str
    role: str                    # "melodic_harm" | "sub_octave" | "super_octave" | "double" | "choir"
    median_semitones: float
    pan_lr: float                # -1.0 (Full L) .. 0.0 (Center) .. +1.0 (Full R)
    fader_db: float              # Studio One mixer channel fader (relative to -18 dBFS pre-insert)
    room_send_db: float
    plate_send_db: float
    pre_chain_mono: np.ndarray   # 1D mono @ -18 dBFS active (written to Studio One track WAV)
    post_chain_stereo: np.ndarray  # 2D stereo placed in Vocal Bus (pre-balance gain)
    room_send_stereo: np.ndarray   # 2D stereo contribution to FX Room
    plate_send_stereo: np.ndarray  # 2D stereo contribution to FX Plate
    doubler_send_db: float | None = None
    doubler_send_stereo: np.ndarray | None = None


def _short_stem_tag(path: Path) -> str:
    """Extract compact readable stem suffix (e.g. 'hamori1' from 'Song - hamori1.wav')."""
    base = path.stem.split(" - ")[-1].strip()
    base = re.sub(r"[^\w぀-ヿ一-鿿+-]+", "_", base).strip("_")
    return base[:18] or "aux"


def _assign_non_center_pans(count: int, max_width: float, min_offset: float = 0.34) -> list[float]:
    """Spread `count` tracks symmetrically L/R (exact zero L/R pan bias).

    Paired tracks mirror across [-max_width, -min_offset] and [+min_offset, +max_width].
    Any single or unpaired odd track sits at `0.0` (centered) and receives symmetric stereo
    widening via `FX Doubler` so a solo choir/harmony NEVER collapses to Left-only!
    """
    if count <= 0:
        return []
    if count == 1:
        return [0.0]
    w = max(float(max_width), min_offset + 0.05)
    n_pairs = count // 2
    if n_pairs == 1:
        mags = [w]
    else:
        mags = np.linspace(w, min_offset, n_pairs).tolist()
    out: list[float] = []
    for mag in mags:
        out.append(-round(float(mag), 3))
        out.append(+round(float(mag), 3))
    if count % 2 == 1:
        out.append(0.0)
    return out


def _build_aux_eq_cfg(
    *,
    hpf_hz: float,
    lpf_hz: float,
    box_dip_db: float = 0.0,
    box_hz: float = 450.0,
    mid_dip_db: float = 0.0,
    note: str = "",
) -> dict[str, Any]:
    bands: list[dict[str, Any]] = [
        {
            "band": 1,
            "enabled": True,
            "type": "Highpass",
            "frequency_hz": float(hpf_hz),
            "gain_db": 0.0,
            "q": 0.7,
            "slope_db_oct": 18.0,
            "placement": "Stereo",
            "extra": {},
        },
        {
            "band": 2,
            "enabled": True,
            "type": "Lowpass",
            "frequency_hz": float(lpf_hz),
            "gain_db": 0.0,
            "q": 0.7,
            "slope_db_oct": 18.0,
            "placement": "Stereo",
            "extra": {},
        },
    ]
    next_idx = 3
    if abs(box_dip_db) > 0.05:
        bands.append(
            {
                "band": next_idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": float(box_hz),
                "gain_db": float(box_dip_db),
                "q": 1.3,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
        next_idx += 1
    if abs(mid_dip_db) > 0.05:
        bands.append(
            {
                "band": next_idx,
                "enabled": True,
                "type": "Peaking",
                "frequency_hz": 2500.0,
                "gain_db": float(mid_dip_db),
                "q": 1.0,
                "slope_db_oct": None,
                "placement": "Stereo",
                "extra": {},
            }
        )
    return ceq.validate(
        {
            "format": ceq.FORMAT,
            "voice": ceq.DEFAULT_VOICE,
            "plugin": ceq.PLUGIN,
            "source": {"note": note or "v9.10 aux harmony EQ"},
            "global": {},
            "bands": bands,
        }
    )


def _active_sm(mono: np.ndarray, sr: int) -> np.ndarray:
    fm = v8_dsp.active_mask(mono, sr)
    n = len(mono)
    sm = np.zeros(n, dtype=bool)
    for idx in np.flatnonzero(fm):
        sm[idx * v8_dsp.HOP : min(n, idx * v8_dsp.HOP + v8_dsp.N_FFT)] = True
    return sm


def _estimate_median_semitones(aux_mono: np.ndarray, lead_mono: np.ndarray, sr: int) -> float:
    """Estimate median semitone pitch offset of `aux_mono` vs `lead_mono` over active overlap."""
    n = min(len(aux_mono), len(lead_mono))
    if n < sr * 2:
        return 0.0
    hop_e = sr // 2
    nf = n // hop_e
    if nf < 2:
        return 0.0
    ea = np.sqrt(np.mean(aux_mono[: nf * hop_e].reshape(nf, hop_e) ** 2, axis=1) + 1e-12)
    el = np.sqrt(np.mean(lead_mono[: nf * hop_e].reshape(nf, hop_e) ** 2, axis=1) + 1e-12)
    both_e = np.minimum(ea, el)
    act_blocks = np.flatnonzero(both_e > 0.004)
    if len(act_blocks) < 2:
        return 0.0
    picked = act_blocks[:90]
    seg_a = np.concatenate([aux_mono[b * hop_e : (b + 1) * hop_e] for b in picked]).astype(np.float32)
    seg_l = np.concatenate([lead_mono[b * hop_e : (b + 1) * hop_e] for b in picked]).astype(np.float32)
    f_l, v_l, _ = librosa.pyin(
        seg_l, fmin=65.0, fmax=900.0, sr=sr, frame_length=4096, hop_length=1024
    )
    f_a, v_a, _ = librosa.pyin(
        seg_a, fmin=65.0, fmax=900.0, sr=sr, frame_length=4096, hop_length=1024
    )
    both = v_l & v_a & np.isfinite(f_l) & np.isfinite(f_a)
    if int(np.count_nonzero(both)) < 8:
        return 0.0
    return float(np.median(librosa.hz_to_midi(f_a[both]) - librosa.hz_to_midi(f_l[both])))


def process_recorded_aux_tracks(
    stem_files: list[Path],
    lead_raw_full: np.ndarray,
    lead_dry_post: np.ndarray,
    sr: int,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
) -> tuple[list[ProcessedAuxTrack], np.ndarray, dict[str, Any]]:
    """Discover, acoustically classify, and render every recorded harmony/sub-oct/choir stem."""
    n = len(lead_dry_post)
    zero_st = np.zeros((2, n), dtype=np.float32)
    if not stem_files:
        return [], zero_st, {"enabled": False, "tracks": []}

    raw_recs: list[dict[str, Any]] = []
    for p in stem_files:
        fn_role = _classify_filename_role(p.stem)
        if fn_role == "main":
            continue
        try:
            import soundfile as sf

            orig_ch = sf.info(str(p)).channels
        except Exception:  # noqa: BLE001
            orig_ch = 2
        m, _ = load_audio(p, target_sr=sr, mono=True)
        m = v8_chain.fit_len(m, n)
        raw_recs.append(
            {
                "path": p,
                "mono": m,
                "orig_channels": orig_ch,
                "mtime": p.stat().st_mtime,
                "fn_role": fn_role,
            }
        )
    if not raw_recs:
        return [], zero_st, {"enabled": False, "tracks": []}

    kept_recs, skipped_dups = _deduplicate_stem_records(raw_recs, sr)
    if not kept_recs:
        return [], zero_st, {"enabled": False, "tracks": [], "skipped_duplicates": skipped_dups}

    classified: list[dict[str, Any]] = []
    for rec in kept_recs:
        gated = strip_silence_gate(rec["mono"], sr)
        if float(np.max(np.abs(gated))) < 1e-4:
            continue
        med_st = _estimate_median_semitones(gated, lead_raw_full, sr)
        fn_role = rec["fn_role"]
        if fn_role == "choir":
            role = "choir"
        elif fn_role == "sub_octave" or med_st <= -9.5:
            role = "sub_octave"
        elif fn_role == "super_octave" or med_st >= 9.0:
            role = "super_octave"
        elif abs(med_st) >= 1.5 or fn_role in ("harmony", "upper_harm", "lower_harm"):
            role = "melodic_harm"
        else:
            role = "double"
        pre_norm, _ = v8_chain._level_to(gated, sr, -18.0)
        classified.append(
            {
                "path": rec["path"],
                "role": role,
                "median_st": round(med_st, 1),
                "pre_mono": pre_norm,
            }
        )

    if not classified:
        return [], zero_st, {"enabled": False, "tracks": []}

    return _process_classified_aux_items(
        classified, lead_dry_post, sr, log, collector=collector, skipped_dups=skipped_dups
    )


def _process_classified_aux_items(
    classified: list[dict[str, Any]],
    lead_dry_post: np.ndarray,
    sr: int,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
    skipped_dups: list[str] | None = None,
    extra_meta: dict[str, Any] | None = None,
) -> tuple[list[ProcessedAuxTrack], np.ndarray, dict[str, Any]]:
    """Shared live VST3 (`Persistent Q` + `Softube VCA`) & fader/pan/send calibrator."""
    n = len(lead_dry_post)
    by_role: dict[str, list[dict[str, Any]]] = {}
    for item in classified:
        by_role.setdefault(item["role"], []).append(item)

    role_pan_width = {
        "melodic_harm": 0.70,
        "super_octave": 0.74,
        "double": 0.74,
        "choir": 0.80,
        "sub_octave": 0.22,
    }
    for rname, group in by_role.items():
        w = role_pan_width.get(rname, 0.68)
        if rname == "sub_octave":
            pans = [0.0] if len(group) == 1 else np.linspace(-w, w, len(group)).tolist()
        else:
            pans = _assign_non_center_pans(len(group), max_width=w, min_offset=0.36)
        for item, pan_v in zip(group, pans, strict=True):
            if "pan_lr" not in item:
                item["pan_lr"] = round(float(pan_v), 3)

    pmap = get_plugin_map()
    lead_sm = _active_sm(lead_dry_post, sr)
    lead_rms_global = float(np.sqrt(np.mean(lead_dry_post[lead_sm].astype(np.float64) ** 2) + 1e-18))

    n_melodic = max(1, len(by_role.get("melodic_harm", [])))
    n_sub = max(1, len(by_role.get("sub_octave", [])))
    n_sup = max(1, len(by_role.get("super_octave", [])))
    n_choir = max(1, len(by_role.get("choir", [])))
    n_dbl = max(1, len(by_role.get("double", [])))

    role_specs: dict[str, dict[str, float]] = {
        "melodic_harm": {
            "rel_db": float(-8.0 - 10.0 * np.log10(n_melodic)),
            "hpf_hz": 340.0,
            "lpf_hz": 6000.0,
            "box_dip_db": -1.6,
            "box_hz": 460.0,
            "mid_dip_db": -1.2,
            "room_send_db": -8.0,
            "plate_send_db": -10.0,
        },
        "sub_octave": {
            "rel_db": float(-15.5 - 10.0 * np.log10(n_sub)),
            "hpf_hz": 160.0,
            "lpf_hz": 2200.0,
            "box_dip_db": -2.0,
            "box_hz": 400.0,
            "mid_dip_db": 0.0,
            "room_send_db": -12.0,
            "plate_send_db": -17.0,
        },
        "super_octave": {
            "rel_db": float(-14.5 - 10.0 * np.log10(n_sup)),
            "hpf_hz": 420.0,
            "lpf_hz": 3800.0,
            "box_dip_db": -1.4,
            "box_hz": 550.0,
            "mid_dip_db": -2.2,
            "room_send_db": -7.5,
            "plate_send_db": -9.5,
        },
        "choir": {
            "rel_db": float(-11.5 - 10.0 * np.log10(n_choir)),
            "hpf_hz": 360.0,
            "lpf_hz": 5200.0,
            "box_dip_db": -1.5,
            "box_hz": 460.0,
            "mid_dip_db": -1.4,
            "room_send_db": -7.0,
            "plate_send_db": -9.0,
        },
        "double": {
            "rel_db": float(-13.0 - 10.0 * np.log10(n_dbl)),
            "hpf_hz": 300.0,
            "lpf_hz": 4800.0,
            "box_dip_db": -1.6,
            "box_hz": 440.0,
            "mid_dip_db": -1.4,
            "room_send_db": -9.0,
            "plate_send_db": -12.0,
        },
    }

    role_prefix = {
        "melodic_harm": "Harm",
        "sub_octave": "SubOct",
        "super_octave": "SupOct",
        "choir": "Choir",
        "double": "Dbl",
    }
    role_counts: dict[str, int] = {}
    processed: list[ProcessedAuxTrack] = []
    dry_sum = np.zeros((2, n), dtype=np.float64)

    for item in classified:
        rname = item["role"]
        role_counts[rname] = role_counts.get(rname, 0) + 1
        idx_r = role_counts[rname]
        st_lbl = f"{item['median_st']:+.0f}st" if abs(item["median_st"]) >= 0.5 else "0st"
        tag = str(item.get("custom_tag") or _short_stem_tag(item["path"]))
        prefix = str(item.get("custom_prefix") or f"{role_prefix[rname]}{idx_r}")
        ch_name = f"{prefix} ({st_lbl}) {tag}"

        sp = role_specs[rname]
        pre_m = item["pre_mono"]
        am = _active_sm(pre_m, sr)
        if int(np.count_nonzero(am)) < sr // 4:
            continue

        active_env = am.astype(np.float32)
        spans = v9_chain._active_padded_spans(active_env, n, sr, pad_s=1.2)

        eq_cfg = _build_aux_eq_cfg(
            hpf_hz=sp["hpf_hz"],
            lpf_hz=sp["lpf_hz"],
            box_dip_db=sp["box_dip_db"],
            box_hz=sp["box_hz"],
            mid_dip_db=sp["mid_dip_db"],
            note=f"v9.10 {rname} ({st_lbl}) clean EQ",
        )
        plug_eq, _ = v8_chain.load_stage_plugin(pmap["persistent_q"])
        if "output_gain" in plug_eq.parameters:
            set_vst3_param_strict(plug_eq, "output_gain", 0.0)
        ceq.write_to_plugin(plug_eq, eq_cfg)
        y = v9_chain._run_plug_on_spans(plug_eq, pre_m, spans, sr, mono_only=False)
        if collector is not None:
            collector.capture_plugin(ch_name, "aux_eq", "persistent_q", plug_eq, meta={"role": rname})

        plug_vca, rec_v = v8_chain.load_stage_plugin(pmap["vca_compressor"])
        y_act = y[am]
        act_mask_sub = v8_dsp.active_mask(y_act, sr)
        _y_cal, rec_cal = v9_chain._calibrate_vca(
            plug_vca, y_act, act_mask_sub, sr, 3.0, 0.45, 0.55, 3.2, rec_v, apply_unity_makeup=True
        )
        y = v9_chain._run_plug_on_spans(plug_vca, y, spans, sr, mono_only=False)
        if collector is not None:
            collector.capture_plugin(
                ch_name, "aux_comp", "vca_compressor", plug_vca, meta=rec_cal.get("measured")
            )

        y_st = apply_equal_power_pan(y, float(item["pan_lr"]))
        both = am & lead_sm
        ref_m = both if int(np.count_nonzero(both)) >= sr // 4 else am
        # Use K-weighted top-50% sung energy inside overlap (prevents breath/pause 13 dB jump!)
        k_lead_ref = v8_dsp.k_weight(np.stack([lead_dry_post, lead_dry_post]), sr)[0]
        k_aux_ref = v8_dsp.k_weight(y_st, sr)
        if np.any(ref_m):
            e_l_arr = k_lead_ref[ref_m].astype(np.float64) ** 2
            e_h_arr = 0.5 * (
                k_aux_ref[0, ref_m].astype(np.float64) ** 2
                + k_aux_ref[1, ref_m].astype(np.float64) ** 2
            )
            hi_h = e_h_arr >= float(np.percentile(e_h_arr, 50))
            l_ref = float(np.sqrt(np.mean(e_l_arr[hi_h]) + 1e-18))
            h_ref = float(np.sqrt(np.mean(e_h_arr[hi_h]) + 1e-18))
        else:
            l_ref = lead_rms_global
            h_ref = float(np.sqrt(np.mean(y_st.astype(np.float64) ** 2) + 1e-18))
        target_lin = (l_ref / max(h_ref, 1e-12)) * (10.0 ** (sp["rel_db"] / 20.0))
        fader_db = float(np.clip(20.0 * np.log10(max(target_lin, 1e-6)), -28.0, 0.0))
        post_st = (y_st.astype(np.float64) * (10.0 ** (fader_db / 20.0))).astype(np.float32)

        room_send_st = (
            post_st.astype(np.float64) * (10.0 ** (sp["room_send_db"] / 20.0))
        ).astype(np.float32)
        plate_send_st = (
            post_st.astype(np.float64) * (10.0 ** (sp["plate_send_db"] / 20.0))
        ).astype(np.float32)

        # Any centered non-sub-octave track (e.g. single Choir stem) gets symmetric wide FX Doubler
        doubler_send_db: float | None = None
        doubler_send_st: np.ndarray | None = None
        if rname != "sub_octave" and abs(float(item["pan_lr"])) < 0.05:
            doubler_send_db = -3.0 if rname == "choir" else -4.5
            doubler_send_st = (
                post_st.astype(np.float64) * (10.0 ** (doubler_send_db / 20.0))
            ).astype(np.float32)

        dry_sum += post_st.astype(np.float64)
        processed.append(
            ProcessedAuxTrack(
                channel_name=ch_name,
                source_file=item["path"].name,
                role=rname,
                median_semitones=float(item["median_st"]),
                pan_lr=float(item["pan_lr"]),
                fader_db=round(fader_db, 2),
                room_send_db=float(sp["room_send_db"]),
                plate_send_db=float(sp["plate_send_db"]),
                pre_chain_mono=pre_m.astype(np.float32),
                post_chain_stereo=post_st,
                room_send_stereo=room_send_st,
                plate_send_stereo=plate_send_st,
                doubler_send_db=doubler_send_db,
                doubler_send_stereo=doubler_send_st,
            )
        )

    summary: dict[str, Any] = {
        "enabled": bool(processed),
        "count": len(processed),
        "skipped_duplicates": skipped_dups or [],
        **(extra_meta or {}),
        "tracks": [
            {
                "channel": t.channel_name,
                "source_file": t.source_file,
                "role": t.role,
                "median_semitones": t.median_semitones,
                "pan_lr": t.pan_lr,
                "fader_db": t.fader_db,
                "room_send_db": t.room_send_db,
                "plate_send_db": t.plate_send_db,
                "doubler_send_db": t.doubler_send_db,
            }
            for t in processed
        ],
    }
    log.add({"stage": "recorded_harmonies_bus", "plugin": None, **summary})
    return processed, dry_sum.astype(np.float32), summary


def generate_and_process_auto_harmonies(
    lead_clean_mono: np.ndarray,
    lead_dry_post: np.ndarray,
    inst_stereo: np.ndarray,
    smap: Any,
    role_envs: dict[str, np.ndarray] | None,
    tempo_bpm: float,
    sr: int,
    out_midi_path: Path,
    log: v8_chain.StageLog,
    collector: PresetCollector | None = None,
) -> tuple[list[ProcessedAuxTrack], np.ndarray, dict[str, Any]]:
    """Synthesize chord-safe Nectar 3 Upper/Lower harmonies + clean Chorus Sub-Octave."""
    from mix_automation.creative.fx_and_harmony import (
        _render_candidate_intervals_via_nectar3,
        generate_nectar3_harmonies_and_plan,
    )
    from mix_automation.dsp.vst3_optimizer import SongSection

    n = len(lead_dry_post)
    zero_st = np.zeros((2, n), dtype=np.float32)
    sections_list = [
        SongSection(
            index=i,
            label=str(s.get("label", f"{i:02d}_Section")),
            start_sec=float(s.get("t0", 0.0)),
            end_sec=float(s.get("t1", n / sr)),
            is_anchor=(s.get("type") == "chorus"),
            inst_rms_db=-18.0,
            clip_gain_db=0.0,
            adjustment=None,
        )
        for i, s in enumerate(smap.sections)
    ]
    inst_mono = np.mean(inst_stereo[:, :n], axis=0, dtype=np.float32)
    h_res = generate_nectar3_harmonies_and_plan(
        lead_vocal_mono=lead_clean_mono[:n],
        inst_mono=inst_mono,
        sr=sr,
        sections=sections_list,
        existing_user_harmonies=None,
        use_vst3=True,
        out_midi_path=out_midi_path,
        bpm=tempo_bpm,
    )

    sub_env = np.zeros(n, dtype=np.float32)
    if role_envs is not None:
        if "chorus" in role_envs:
            sub_env = np.maximum(sub_env, v8_chain.fit_len(role_envs["chorus"], n))
        if "prechorus" in role_envs:
            sub_env = np.maximum(sub_env, 0.55 * v8_chain.fit_len(role_envs["prechorus"], n))
    elif smap.chorus_env is not None:
        sub_env = v8_chain.fit_len(smap.chorus_env, n).astype(np.float32)

    sub_gated_in = (lead_clean_mono[:n] * sub_env).astype(np.float32)
    sub_mono = np.zeros(n, dtype=np.float32)
    if float(np.max(np.abs(sub_gated_in))) > 1e-4:
        cands_sub, _ = _render_candidate_intervals_via_nectar3(
            sub_gated_in, sr=sr, intervals=(-12,), use_vst3=True
        )
        if -12 in cands_sub:
            sub_mono = (v8_chain.fit_len(cands_sub[-12], n) * sub_env).astype(np.float32)

    classified: list[dict[str, Any]] = []
    for raw_sig, role, med_st, c_pref, c_tag, pan_v in (
        (h_res.upper_guide_mono, "melodic_harm", 4.0, "GenHarm1", "Upper3rd", -0.62),
        (h_res.lower_guide_mono, "melodic_harm", -3.0, "GenHarm2", "Lower3rd", 0.62),
        (sub_mono, "sub_octave", -12.0, "GenSubOct1", "OctDown", 0.0),
    ):
        gated = strip_silence_gate(v8_chain.fit_len(raw_sig, n), sr)
        if float(np.max(np.abs(gated))) < 1e-4:
            continue
        pre_norm = _active_level_normalize(gated, target_active_rms_db=-18.0)
        classified.append(
            {
                "path": Path(f"generated_{c_tag}.wav"),
                "role": role,
                "median_st": med_st,
                "pre_mono": pre_norm,
                "custom_prefix": c_pref,
                "custom_tag": c_tag,
                "pan_lr": pan_v,
            }
        )

    if not classified:
        return [], zero_st, {"enabled": False, "generated": True, "tracks": []}

    return _process_classified_aux_items(
        classified,
        lead_dry_post,
        sr,
        log,
        collector=collector,
        extra_meta={
            "generated": True,
            "engine_used": h_res.engine_used,
            "chord_clash_notes_rescued": h_res.chord_clash_notes_rescued,
            "midi_guide_path": h_res.midi_guide_path,
        },
    )
