"""End-to-end v11 orchestrator: stem loading, slice extraction, VST3 render, and Studio One 5.5 export."""

from __future__ import annotations

import json
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_automation.io.audio_loader import consolidate_vocal_stem_folder, load_audio
from mix_automation.pipeline import discover_song_assets
from mix_automation.v8 import s1_export as v8_s1
from mix_automation.v9 import s1_automation as s1_auto
from mix_automation.v9.plugin_slots import PresetCollector
from mix_automation.v9.s1_export import (
    BusChannelSpec,
    LiveTrackSpec,
    SendSpec,
    check_song_v9,
    write_live_song,
)
from mix_automation.v11.analyzer import (
    _frame_rms_db,
    _noise_floor_gate_db,
    _to_mono,
    _to_stereo_2xn,
    diagnose_song,
)
from mix_automation.v11.dsp_core import (
    CH_FX_DELAY,
    CH_FX_PLATE,
    CH_FX_ROOM,
    CH_LEAD,
    CH_MASTER,
    CH_VOCAL_BUS,
    PluginPool,
    execute_v11_chain,
)
from mix_automation.v11.models import (
    LEGACY_SPACE_BUMP_CUTOFF_ISO,
    SPACE_BASELINE_VERSION,
    DistanceCueWeights,
    SongDiagnosis,
    V11FeatureFlags,
    V11MacroIntent,
    V11RenderResult,
    default_feature_flags,
)
from mix_automation.v11.planner import build_chain_plan, format_plan_markdown
from mix_automation.v11_2 import constants as K2
from mix_automation.v11_2.cache import DIAG_CACHE_DIR, diagnose_song_cached
from mix_automation.v11_2.harmony import HarmonyLane, discover_harmony_lanes
from mix_automation.v11_2.intake import resolve_song_intake
from mix_automation.v11_2.profiler import StageProfiler

DEFAULT_PREF_PATH = Path("profiles/v11_user_preferences.json")


def load_song_audio_pair(song_dir: Path, target_sr: int = 44100) -> tuple[np.ndarray, np.ndarray, int, str]:
    """Load main lead vocal (mono) and backing track (stereo 2xN) from a raw song directory."""
    assets = discover_song_assets(song_dir)
    inst_path = assets.get("inst")
    stem_files = list(assets.get("stems") or [])
    if not isinstance(inst_path, Path):
        raise FileNotFoundError(f"Instrumental/off-vocal stem not found in {song_dir}")
    if not stem_files:
        raise FileNotFoundError(f"Main vocal stem not found in {song_dir}")

    inst_audio, sr = load_audio(inst_path, target_sr=target_sr, mono=False)
    inst_st = _to_stereo_2xn(inst_audio)
    consolidated = consolidate_vocal_stem_folder(stem_files, target_sr=sr)
    lead_mono = _to_mono(consolidated.lead_mono)
    n = min(lead_mono.size, inst_st.shape[1])
    return lead_mono[:n].astype(np.float32), inst_st[:, :n].astype(np.float32), int(sr), song_dir.name


def select_representative_slice(
    vocal_mono: np.ndarray,
    inst_stereo: np.ndarray,
    sr: int,
    *,
    slice_dur_s: float = 36.0,
) -> tuple[float, float]:
    """Automatically pick a high-value window guaranteed to cover actual sung vocals (even chorus-only takes)."""
    n = min(vocal_mono.size, inst_stereo.shape[1])
    dur_s = n / float(sr)
    if dur_s <= slice_dur_s + 2.0:
        return 0.0, dur_s

    hop_s = 0.25
    v_rms = _frame_rms_db(vocal_mono.astype(np.float64), sr, win_ms=500.0, hop_ms=250.0)
    b_rms = _frame_rms_db(_to_mono(inst_stereo), sr, win_ms=500.0, hop_ms=250.0)
    m = min(v_rms.size, b_rms.size)
    v_rms, b_rms = v_rms[:m], b_rms[:m]

    # Noise-floor-aware vocal gate (works identically for full songs AND 30s chorus-only recordings!)
    v_thr = max(_noise_floor_gate_db(v_rms, rel_drop_db=14.0, floor_margin_db=5.5), -48.0)
    v_act = (v_rms > v_thr).astype(np.float64)
    act_idx = np.flatnonzero(v_act > 0.5)

    # If the user only sang a single section (e.g. chorus-only take <= slice_dur_s + 4s),
    # frame the entire sung span cleanly with ~1.5s lead-in/out!
    if act_idx.size > 0:
        first_s = float(act_idx[0]) * hop_s
        last_s = float(act_idx[-1] + 1) * hop_s
        sung_span_s = last_s - first_s
        if sung_span_s <= slice_dur_s + 4.0:
            s0 = max(0.0, first_s - 1.5)
            s1 = min(dur_s, max(last_s + 1.5, s0 + min(slice_dur_s, sung_span_s + 3.0)))
            return round(s0, 2), round(s1, 2)

    win_f = max(4, round(slice_dur_s / hop_s))
    best_score = -1e9
    best_idx = int(act_idx[0]) if act_idx.size > 0 else 0
    for i in range(0, max(1, m - win_f), 2):
        va = v_act[i : i + win_f]
        act_frac = float(np.mean(va))
        if act_frac < 0.15 and act_idx.size > 0:
            continue
        br = b_rms[i : i + win_f]
        vr = v_rms[i : i + win_f]
        # Strongly prioritize actual sung coverage + energetic chorus transition
        contrast = float(np.percentile(br, 90) - np.percentile(br, 20))
        chorus_energy = float(np.percentile(br, 85))
        sung_energy = float(np.mean(vr[va > 0.5])) if np.any(va > 0.5) else -60.0
        score = 8.0 * act_frac + 0.30 * min(contrast, 10.0) + 0.10 * chorus_energy + 0.08 * sung_energy
        if score > best_score:
            best_score = score
            best_idx = i
    start_s = round(best_idx * hop_s, 2)
    return start_s, round(min(dur_s, start_s + slice_dur_s), 2)


_CONTEXT_SCALES: tuple[tuple[str, float], ...] = (
    ("packing_density", 0.22),
    ("spectral_tilt_db_per_oct", 1.1),
    ("mid_occupancy", 0.25),
    ("diffuse_energy_ratio", 0.15),
    ("syllable_rate_hz", 1.6),
    ("tempo_bpm", 35.0),
)


def song_context_features(diag: SongDiagnosis) -> dict[str, float]:
    """Extract continuous genre-agnostic acoustic features for conditional anchor prediction."""
    return {
        "packing_density": round(float(diag.backing.packing_density), 4),
        "spectral_tilt_db_per_oct": round(float(diag.backing.spectral_tilt_db_per_oct), 4),
        "mid_occupancy": round(float(diag.backing.mid_occupancy), 4),
        "diffuse_energy_ratio": round(float(diag.backing.diffuse_energy_ratio), 4),
        "syllable_rate_hz": round(float(diag.vocal.syllable_rate_hz), 4),
        "tempo_bpm": round(float(diag.tempo_bpm), 2),
    }


def _context_vector(feat: dict[str, float]) -> np.ndarray:
    return np.asarray(
        [float(feat.get(k, 0.0)) / scale for k, scale in _CONTEXT_SCALES],
        dtype=np.float64,
    )


# 2fb846b raised the space-send baseline by Room +2.0 dB / Plate +1.8 dB (mean +1.9 dB).
# planner._plan_space maps space_amount to amt_shift_db = 3.5 * space_amount.
_SPACE_BASELINE_BUMP_DB = 1.9
_SPACE_AMOUNT_DB_PER_UNIT = 3.5


def infer_anchor_space_baseline_version(anchor: dict[str, Any]) -> int:
    """Return the space baseline version an anchor's `best_intent` was judged under."""
    explicit = anchor.get("space_baseline_version")
    if explicit is not None:
        try:
            return int(explicit)
        except (TypeError, ValueError):
            pass
    updated_at = anchor.get("updated_at")
    if isinstance(updated_at, str) and updated_at.strip() and updated_at.strip() < LEGACY_SPACE_BUMP_CUTOFF_ISO:
        return 1
    return SPACE_BASELINE_VERSION


def align_anchor_intent_for_planner(
    anchor: dict[str, Any],
    *,
    target_space_baseline_version: int = SPACE_BASELINE_VERSION,
) -> V11MacroIntent:
    """Rebase an anchor's `best_intent.space_amount` onto the target space baseline (read-only)."""
    intent = V11MacroIntent.from_dict(anchor.get("best_intent") or {})
    src_ver = infer_anchor_space_baseline_version(anchor)
    if src_ver == 1 and target_space_baseline_version == 2:
        shifted = float(np.clip(intent.space_amount - _SPACE_BASELINE_BUMP_DB / _SPACE_AMOUNT_DB_PER_UNIT, -1.0, 1.0))
        return replace(intent, space_amount=round(shifted, 4))
    return intent


def predict_intent_from_anchors(
    diag: SongDiagnosis,
    song_anchors: dict[str, dict[str, Any]],
    *,
    neutral_prior_weight: float = 0.20,
    align_space_version: bool = True,
) -> V11MacroIntent:
    """Predict a song-appropriate V11MacroIntent via RBF kernel interpolation over stored song anchors.

    Avoids collapsing diverse genres into a single static global average while shrinking smoothly
    toward neutral 0.0 if an unseen song is acoustically far from all known anchors.
    """
    if not song_anchors:
        return V11MacroIntent()
    q_vec = _context_vector(song_context_features(diag))
    neutral_vec = V11MacroIntent().to_vector()
    weighted_sum = neutral_prior_weight * neutral_vec
    total_w = float(neutral_prior_weight)

    for anchor in song_anchors.values():
        feat = anchor.get("song_features")
        intent_d = anchor.get("best_intent")
        if not isinstance(feat, dict) or not isinstance(intent_d, dict):
            continue
        a_vec = _context_vector(feat)
        dist2 = float(np.sum((q_vec - a_vec) ** 2))
        rounds = max(1, min(int(anchor.get("rounds_completed", 1)), 6))
        # Gaussian RBF kernel in normalized acoustic feature space
        w = float(np.exp(-0.5 * dist2) * (rounds / 4.0))
        a_intent = align_anchor_intent_for_planner(anchor) if align_space_version else V11MacroIntent.from_dict(intent_d)
        weighted_sum += w * a_intent.to_vector()
        total_w += w

    return V11MacroIntent.from_vector(weighted_sum / max(total_w, 1e-9))


def load_user_preferences(
    pref_path: Path = DEFAULT_PREF_PATH,
    *,
    diag: SongDiagnosis | None = None,
    feature_flags: V11FeatureFlags | None = None,
) -> tuple[V11MacroIntent, DistanceCueWeights]:
    """Load context-conditioned macro intent (if diag + song_anchors available) and distance cue weights."""
    if not pref_path.exists():
        return V11MacroIntent(), DistanceCueWeights()
    data = json.loads(pref_path.read_text(encoding="utf-8"))
    weights = DistanceCueWeights.from_dict(data.get("distance_cue_weights", {}))
    anchors = data.get("song_anchors")
    if diag is not None and isinstance(anchors, dict) and anchors:
        align = feature_flags.space_anchor_version_align if feature_flags else True
        intent = predict_intent_from_anchors(diag, anchors, align_space_version=align)
    else:
        intent = V11MacroIntent.from_dict(data.get("macro_intent", {}))
    return intent, weights


def _export_v11_studio_one_song(
    out_dir: Path,
    song_name: str,
    lead_raw_wav: Path,
    inst_raw_wav: Path,
    sr: int,
    tempo_bpm: float,
    render_out: dict[str, Any],
    collector: PresetCollector,
    *,
    backup_wav: Path | None = None,
    harmony_wavs: list[tuple[HarmonyLane, Path, dict[str, Any]]] | None = None,
) -> tuple[Path, list[str]]:
    """Export the exact dynamically selected v11 VST3 chain to a live PreSonus Studio One 5.5 `.song`."""
    uid_vbus = v8_s1._uid()
    uid_room = v8_s1._uid()
    uid_plate = v8_s1._uid()
    uid_delay = v8_s1._uid()

    def _inserts_for(channel: str) -> tuple[tuple[str, str], ...]:
        return tuple(
            (ins.s1_spec_key, ins.preset_rel_path)
            for ins in collector.inserts
            if ins.channel == channel
        )

    fx_meta = render_out["fx_meta"]
    fx_channels: list[BusChannelSpec] = []
    lead_sends: list[SendSpec] = []
    gf = bool(render_out.get("graph_first"))
    presets = dict(collector.presets)
    sc_sends: list[SendSpec] = []

    def _sc_comp_for(name: str, label: str, channel: str) -> tuple[str, str, str] | None:
        """Graph-First: Studio One native Compressor keyed by the Lead (post-fader send to its SC input)."""
        sc = (fx_meta.get(name) or {}).get("sc_duck") if gf else None
        if not isinstance(sc, dict):
            return None
        slot = len(_inserts_for(channel)) + 1
        fx_uid, dev_uid = v8_s1._uid(), v8_s1._uid()
        preset_path = f"Presets/Channels/{label}/{slot} - Compressor.fxpreset"
        presets[preset_path] = s1_auto.render_s1_native_compressor_fxpreset(
            threshold_db=float(sc["threshold_db"]),
            ratio=float(sc["ratio"]),
            attack_ms=float(sc["attack_ms"]),
            release_ms=float(sc["release_ms"]),
            knee_db=float(sc["knee_db"]),
            lookahead=bool(sc.get("lookahead", False)),
        )
        sc_sends.append(
            SendSpec(
                dest_uid=dev_uid,
                dest_label=f"{label} · インサート · {slot} - Compressor/SC",
                level_db=0.0,
                dest_port="AudioInput01",
            )
        )
        return fx_uid, dev_uid, preset_path

    if "room" in fx_meta:
        fx_channels.append(
            BusChannelSpec(
                kind="AudioEffectChannel",
                uid=uid_room,
                label="FX Room",
                color="FF66CCFF",
                gain_db=float(fx_meta["room"]["fader_db"]),
                dest_uid=uid_vbus,
                dest_label="Vocal Bus",
                solo_safe=True,
                inserts=_inserts_for(CH_FX_ROOM),
            )
        )
        lead_sends.append(SendSpec(dest_uid=uid_room, dest_label="FX Room", level_db=0.0))

    if "plate" in fx_meta:
        fx_channels.append(
            BusChannelSpec(
                kind="AudioEffectChannel",
                uid=uid_plate,
                label="FX Plate",
                color="FFCC88FF",
                gain_db=float(fx_meta["plate"]["fader_db"]),
                dest_uid=uid_vbus,
                dest_label="Vocal Bus",
                solo_safe=True,
                inserts=_inserts_for(CH_FX_PLATE),
                sc_comp=_sc_comp_for("plate", "FX Plate", CH_FX_PLATE),
            )
        )
        lead_sends.append(SendSpec(dest_uid=uid_plate, dest_label="FX Plate", level_db=0.0))

    if "delay" in fx_meta:
        fx_channels.append(
            BusChannelSpec(
                kind="AudioEffectChannel",
                uid=uid_delay,
                label="FX Delay",
                color="FFFFCC66",
                gain_db=float(fx_meta["delay"]["fader_db"]),
                dest_uid=uid_vbus,
                dest_label="Vocal Bus",
                solo_safe=True,
                inserts=_inserts_for(CH_FX_DELAY),
                sc_comp=_sc_comp_for("delay", "FX Delay", CH_FX_DELAY),
            )
        )
        lead_sends.append(SendSpec(dest_uid=uid_delay, dest_label="FX Delay", level_db=0.0))

    for key in ("mid_sat", "mid_body"):
        if key in fx_meta:
            uid_mid = v8_s1._uid()
            mid_label = str(fx_meta[key]["channel"])
            fx_channels.append(
                BusChannelSpec(
                    kind="AudioEffectChannel",
                    uid=uid_mid,
                    label=mid_label,
                    color="FFD35400",
                    gain_db=float(fx_meta[key]["fader_db"]),
                    dest_uid=uid_vbus,
                    dest_label="Vocal Bus",
                    solo_safe=True,
                    inserts=_inserts_for(mid_label),
                )
            )
            lead_sends.append(SendSpec(dest_uid=uid_mid, dest_label=mid_label, level_db=0.0))

    # Encode multi-cue distance-lock automation into Studio One native `.envelopex` on Vocal Lead
    auto_t = np.asarray(render_out["auto_times_s"], dtype=np.float64)
    auto_db = np.asarray(render_out["auto_values_db"], dtype=np.float64)
    base_db = float(render_out["base_place_db"])
    if gf:
        # Graph-First: the Lead volume lane carries only the distance automation the render used;
        # the placement sits on the Vocal Bus fader (after the bus glue), exactly as rendered.
        pts_s = [(float(t), float(g)) for t, g in render_out["lead_auto_points_s"]]
        lead_fader_db = 0.0
        vbus_fader_db = float(render_out["vocal_bus_fader_db"])
    else:
        pts_s = s1_auto.simplify_automation_points(auto_t, auto_db + base_db, tol_db=0.12)
        lead_fader_db = base_db
        vbus_fader_db = 0.0
    pts_beats = [(t_s * tempo_bpm / 60.0, g_db) for t_s, g_db in pts_s]
    env_bytes = s1_auto.encode_envelopex(pts_beats)

    group_buses = [
        BusChannelSpec(
            kind="AudioGroupChannel",
            uid=uid_vbus,
            label="Vocal Bus",
            color="FF4499FF",
            gain_db=vbus_fader_db,
            dest_uid=v8_s1.MASTER_UID,
            dest_label=v8_s1.MASTER_LABEL,
            inserts=_inserts_for(CH_VOCAL_BUS),
        )
    ]
    harmony_tracks: list[LiveTrackSpec] = []
    if harmony_wavs:
        # Harmony lanes -> their group bus (Harmony Bus, or Harmony Center / Harmony Wide) -> Main, as rendered
        bus_uid: dict[str, str] = {}
        bus_fader = {str(h["bus"]): float(h.get("bus_fader_db", 0.0)) for _l, _w, h in harmony_wavs}
        for bus_label, fader_db in bus_fader.items():
            bus_uid[bus_label] = v8_s1._uid()
            group_buses.append(
                BusChannelSpec(
                    kind="AudioGroupChannel",
                    uid=bus_uid[bus_label],
                    label=bus_label,
                    color="FF9966CC",
                    gain_db=fader_db,
                    dest_uid=v8_s1.MASTER_UID,
                    dest_label=v8_s1.MASTER_LABEL,
                    inserts=_inserts_for(bus_label),
                )
            )
        harmony_tracks = [
            LiveTrackSpec(
                name=lane.track_name,
                wav=wav,
                color="FFBB88DD",
                stereo=lane.stereo,
                gain_db=float(h["fader_db"]),
                dest_uid=bus_uid[str(h["bus"])],
                dest_label=str(h["bus"]),
                inserts=_inserts_for(lane.track_name),
            )
            for lane, wav, h in harmony_wavs
        ]

    if render_out.get("lead_on_bus"):
        # Non-destructive ride: unridden take on "Vocal Raw" (volume lane = ride + pan-law compensation) -> stereo
        # "Vocal Lead" bus (inserts, sends, distance automation on the bus volume) -> Vocal Bus, as rendered.
        raw = render_out["ride"]["raw_track"]
        uid_lead = v8_s1._uid()
        group_buses.insert(
            0,
            BusChannelSpec(
                kind="AudioGroupChannel",
                uid=uid_lead,
                label="Vocal Lead",
                color="FF33AAFF",
                gain_db=lead_fader_db,
                dest_uid=uid_vbus,
                dest_label="Vocal Bus",
                inserts=_inserts_for(CH_LEAD),
                sends=(*lead_sends, *sc_sends),
                automation_read=True,
                volume_envelopex=env_bytes,
            ),
        )
        lead_track = LiveTrackSpec(
            name="Vocal Raw",
            wav=lead_raw_wav,
            color="FF33AAFF",
            stereo=False,
            gain_db=-float(K2.S1_MONO_TO_STEREO_PAN_DB) - float(raw["trim_db"]),  # the lane at 0 dB ride
            dest_uid=uid_lead,
            dest_label="Vocal Lead",
            automation_read=True,
            volume_envelopex=s1_auto.encode_envelopex(
                [(t_s * tempo_bpm / 60.0, g_db) for t_s, g_db in raw["lane_points_s_db"]]
            ),
            show_volume_lane=True,
        )
    else:
        lead_track = LiveTrackSpec(
            name="Vocal Lead (v11)",
            wav=lead_raw_wav,
            color="FF33AAFF",
            stereo=False,
            gain_db=lead_fader_db,
            dest_uid=uid_vbus,
            dest_label="Vocal Bus",
            inserts=_inserts_for(CH_LEAD),
            sends=(*lead_sends, *sc_sends),
            automation_read=True,
            volume_envelopex=env_bytes,
            show_automation=True,
        )
    tracks = [
        lead_track,
        *(
            [
                LiveTrackSpec(
                    name="Vocal Lead (no ride, backup)",
                    wav=backup_wav,
                    color="FF7799AA",
                    stereo=False,
                    mute=True,
                    dest_uid=uid_vbus,
                    dest_label="Vocal Bus",
                )
            ]
            if backup_wav is not None
            else []
        ),
        *harmony_tracks,
        LiveTrackSpec(
            name="Inst (Off-Vocal)",
            wav=inst_raw_wav,
            color="FFFF8833",
            stereo=True,
            gain_db=float(render_out["inst_in_gain_db"]),
            dest_uid=v8_s1.MASTER_UID,
            dest_label=v8_s1.MASTER_LABEL,
        ),
    ]

    song_path = out_dir / f"{song_name}_v11_live.song"
    if song_path.exists():
        idx = 2
        while (out_dir / f"{song_name}_v11_live_{idx:02d}.song").exists():
            idx += 1
        song_path = out_dir / f"{song_name}_v11_live_{idx:02d}.song"
    write_live_song(
        song_path=song_path,
        tracks=tracks,
        group_buses=group_buses,
        fx_channels=fx_channels,
        presets=presets,
        sr=sr,
        tempo_bpm=tempo_bpm,
        title=f"{song_name} (v11 Dynamic Clean Core)",
        master_inserts=list(_inserts_for(CH_MASTER)),
    )
    issues = check_song_v9(song_path)
    return song_path, issues


def run_v11_song(
    song_dir: Path,
    out_dir: Path,
    *,
    intent: V11MacroIntent | None = None,
    cue_weights: DistanceCueWeights | None = None,
    enable_backing_ducking: bool = False,
    slice_mode: bool = False,
    slice_start_s: float | None = None,
    slice_dur_s: float = 36.0,
    export_s1: bool = True,
    pool: PluginPool | None = None,
    precomputed_diag: SongDiagnosis | None = None,
    feature_flags: V11FeatureFlags | None = None,
    ride_strength: float | None = None,
    harmony_level_offset_db: float = 0.0,
    extra_params: dict[str, Any] | None = None,
    recipe_name: str | None = None,
    cache_diagnosis: bool = True,
) -> V11RenderResult:
    """Run the full v11 pipeline (or fast representative slice) for a song directory.

    ``cache_diagnosis`` keeps the diagnosis of a song on disk (data/cache/v11_diag); it is made again when the
    audio or the diagnosis code changes. ``extra_params`` / ``recipe_name`` come from a recipe (v11_2/recipes.py).
    """
    t0 = time.perf_counter()
    prof = StageProfiler()
    out_dir.mkdir(parents=True, exist_ok=True)
    flags = feature_flags or default_feature_flags()
    head_log: list[dict[str, Any]] = [{"stage": "recipe", "name": recipe_name}] if recipe_name else []
    lanes: list[HarmonyLane] = []
    with prof.stage("load_audio"):
        if flags.smart_intake:
            bundle = resolve_song_intake(song_dir, smart=True, with_harmony=flags.harmony_lanes)
            lead_full, inst_full, sr, song_name = bundle.lead_mono, bundle.inst_stereo, bundle.sr, bundle.song_name
            lanes = bundle.harmony_lanes
            head_log.append({"stage": "smart_intake", "intake_report": bundle.intake_report})
        else:
            lead_full, inst_full, sr, song_name = load_song_audio_pair(song_dir)

    # Always diagnose on the full song so dynamic plugin selection reflects the whole track
    with prof.stage("diagnose"):
        diag = precomputed_diag or diagnose_song_cached(
            diagnose_song, lead_full, inst_full, sr, song_name, DIAG_CACHE_DIR if cache_diagnosis else None
        )

    if intent is None or cue_weights is None:
        saved_i, saved_w = load_user_preferences(diag=diag, feature_flags=feature_flags)
        intent = intent or saved_i
        cue_weights = cue_weights or saved_w

    plan = build_chain_plan(
        diag,
        intent,
        enable_backing_ducking=enable_backing_ducking,
        feature_flags=feature_flags,
        ride_strength=ride_strength,
        extra_params=extra_params,
    )

    if plan.feature_flags.harmony_lanes and not flags.smart_intake:
        with prof.stage("harmony_lanes"):
            lanes = discover_harmony_lanes(song_dir, sr, lead_full.size, lead_full)

    if slice_mode:
        if slice_start_s is None:
            s0, s1 = select_representative_slice(lead_full, inst_full, sr, slice_dur_s=slice_dur_s)
        else:
            s0 = max(0.0, float(slice_start_s))
            s1 = min(lead_full.size / float(sr), s0 + float(slice_dur_s))
        i0, i1 = round(s0 * sr), round(s1 * sr)
        lead_in = lead_full[i0:i1]
        inst_in = inst_full[:, i0:i1]
        lanes = [lane.sliced(i0, i1) for lane in lanes]
    else:
        lead_in = lead_full
        inst_in = inst_full

    collector = PresetCollector() if export_s1 else None
    t_exec = time.perf_counter()
    render_out = execute_v11_chain(
        lead_in,
        inst_in,
        sr,
        diag,
        plan,
        cue_weights=cue_weights,
        pool=pool,
        collector=collector,
        harmony_lanes=lanes,
        harmony_level_offset_db=harmony_level_offset_db,
    )
    prof.records.append(("execute_chain", time.perf_counter() - t_exec))

    mix_wav = out_dir / f"{song_name}_v11_mix.wav"
    mix14_wav = out_dir / f"{song_name}_v11_listen_-14LUFS.wav"
    vbus_wav = out_dir / f"{song_name}_v11_vocal_bus.wav"
    sf.write(mix_wav, render_out["master"].T, sr, subtype="PCM_24")
    sf.write(mix14_wav, render_out["master_14lufs"].T, sr, subtype="PCM_24")
    sf.write(vbus_wav, render_out["vocal_bus"].T, sr, subtype="PCM_24")
    if render_out.get("harmony_bus") is not None:
        sf.write(out_dir / f"{song_name}_v11_harmony_bus.wav", render_out["harmony_bus"].T, sr, subtype="PCM_24")

    # Save readable Japanese diagnosis & chain selection rationale
    plan_md_path = out_dir / "diagnosis_and_chain.md"
    plan_md_path.write_text(format_plan_markdown(diag, plan), encoding="utf-8")

    song_path_str: str | None = None
    s1_issues: list[str] = []
    t_s1 = time.perf_counter()
    if export_s1 and collector is not None:
        stems_dir = out_dir / "s1_stems"
        stems_dir.mkdir(parents=True, exist_ok=True)
        lead_raw_wav = stems_dir / "Vocal_Lead_Staged.wav"
        inst_raw_wav = stems_dir / "Inst_Raw.wav"
        # Export the exact chain input (gain-staged, plus the printed M5 ride) so Studio One reproduces 1:1
        g_lin = 10.0 ** (float(render_out["lead_in_gain_db"]) / 20.0)
        staged = (lead_in.astype(np.float64) * g_lin).astype(np.float32)
        backup_wav: Path | None = None
        if render_out.get("lead_on_bus"):
            # The ride stays an editable volume lane: the WAV is the take at one constant gain, so no backup is needed
            trim_lin = 10.0 ** (float(render_out["ride"]["raw_track"]["trim_db"]) / 20.0)
            raw_take = (render_out["lead_staged"].astype(np.float64) * trim_lin).astype(np.float32)
            fits_pcm = float(np.max(np.abs(raw_take), initial=0.0)) < 1.0
            sf.write(lead_raw_wav, raw_take, sr, subtype="PCM_24" if fits_pcm else "FLOAT")
            (out_dir / "ride.json").write_text(json.dumps(render_out["ride"], ensure_ascii=False, indent=1), encoding="utf-8")
        else:
            sf.write(lead_raw_wav, render_out.get("lead_chain_input", staged), sr, subtype="PCM_24")
        if render_out.get("ride") and not render_out.get("lead_on_bus"):
            backup_wav = stems_dir / "Vocal_Lead_NoRide_Backup.wav"
            sf.write(backup_wav, staged, sr, subtype="PCM_24")
            (out_dir / "ride.json").write_text(json.dumps(render_out["ride"], ensure_ascii=False, indent=1), encoding="utf-8")
        sf.write(inst_raw_wav, inst_in.T.astype(np.float32), sr, subtype="PCM_24")
        meta_by_name = {h["name"]: h for h in render_out.get("harmony") or []}
        harmony_wavs: list[tuple[HarmonyLane, Path, dict[str, Any]]] = []
        for i, lane in enumerate(ln for ln in lanes if ln.name in meta_by_name):
            h_wav = stems_dir / f"Harmony_{i + 1:02d}.wav"
            sf.write(h_wav, lane.audio.T.astype(np.float32), sr, subtype="PCM_24")
            harmony_wavs.append((lane, h_wav, meta_by_name[lane.name]))
        song_path, s1_issues = _export_v11_studio_one_song(
            out_dir,
            song_name,
            lead_raw_wav,
            inst_raw_wav,
            sr,
            diag.tempo_bpm,
            render_out,
            collector,
            backup_wav=backup_wav,
            harmony_wavs=harmony_wavs,
        )
        song_path_str = str(song_path)
    prof.records.append(("s1_export", time.perf_counter() - t_s1))
    stage_log = [*head_log, *render_out["stage_log"], {"stage": "profile", "seconds": {k: round(v, 2) for k, v in prof.summary().items()}}]

    elapsed = time.perf_counter() - t0
    res = V11RenderResult(
        song_name=song_name,
        out_dir=str(out_dir),
        mix_wav=str(mix_wav),
        vocal_bus_wav=str(vbus_wav),
        song_path=song_path_str,
        diagnosis=diag,
        plan=plan,
        distance=render_out["distance"],
        stage_log=stage_log,
        s1_issues=s1_issues,
        elapsed_s=elapsed,
    )
    (out_dir / "v11_report.json").write_text(
        json.dumps(res.to_dict(), ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return res
