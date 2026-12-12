"""v10 Studio One 5.5 `.song` Exporter (1:1 Native VST3 Presets + Macro Volume Automation).

Reuses `v9/s1_export.py` (`write_live_song`, `check_song_v9`, `LiveTrackSpec`, `BusChannelSpec`,
`SendSpec`) and `v9/s1_automation.py` (`encode_envelopex`, `simplify_automation_points`) strictly
read-only so `src/mix_automation/v9/` remains 100% untouched.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_automation.v8 import s1_export as v8_s1
from mix_automation.v9 import s1_automation as v9_auto
from mix_automation.v9.chain import (
    CH_FX_DELAY,
    CH_FX_DOUBLER,
    CH_FX_PLATE,
    CH_FX_ROOM,
    CH_LEAD,
    CH_MASTER,
    CH_VOCAL_BUS,
)
from mix_automation.v9.plugin_slots import CapturedInsert, PresetCollector
from mix_automation.v9.s1_export import (
    BusChannelSpec,
    LiveTrackSpec,
    SendSpec,
    check_song_v9,
    write_live_song,
)

EXPORT_TAG = "v10_0_0_live"


def _read_stereo(p: Path) -> np.ndarray:
    a, _ = sf.read(str(p), always_2d=True, dtype="float32")
    return a.T if a.shape[1] >= 2 else np.vstack([a[:, 0], a[:, 0]])


def _read_mono(p: Path) -> np.ndarray:
    a, _ = sf.read(str(p), dtype="float32")
    return a if a.ndim == 1 else a.mean(axis=1)


def export_v10_song(
    v10_dir: Path | str,
    out_dir: Path | str | None = None,
    template: Path = v8_s1.TEMPLATE_SONG,
    tag: str = EXPORT_TAG,
    load_presets_check: bool = False,
) -> dict[str, Any]:
    """Export an editable 1:1 Studio One 5.5 `.song` from a completed v10 output directory."""
    from mix_automation.v8.engine import song_slug

    d = Path(v10_dir)
    rp = d / "v10_report.json"
    if not rp.exists():
        raise v8_s1.S1ExportError(f"{rp} not found")
    rep = json.loads(rp.read_text(encoding="utf-8"))

    presets_dir = d / "s1_presets"
    stems_dir = d / "stems"
    lead_l0_wav = stems_dir / "lead_l0_mono.wav"
    if not (presets_dir / "manifest.json").exists() or not lead_l0_wav.exists():
        raise v8_s1.S1ExportError(f"Missing s1_presets/manifest.json or stems/lead_l0_mono.wav in {d}")

    sr = int(rep["sr"])
    tempo_bpm = float(rep.get("tempo_bpm") or 120.0)
    slug = song_slug(rep["song"])

    master_info = rep.get("master") or {}
    bus_info = rep.get("vocal_bus") or {}
    work_gain_db = float(master_info.get("mix_work_gain_db", 0.0))
    bal_gain_db = float(bus_info.get("balance_gain_db", 0.0))
    g_work = np.float32(10.0 ** (work_gain_db / 20.0))

    # Vocal Bus fader carries balance_gain + mix_work_gain so Lead inserts see exact Layer 0 gain staging
    total_vbus_db = bal_gain_db + work_gain_db
    vbus_fader_db = float(np.clip(total_vbus_db, -24.0, 6.0))
    vbus_resid_db = total_vbus_db - vbus_fader_db

    captured_presets, captured_inserts = PresetCollector.load_from_dir(presets_dir)
    inserts_by_ch: dict[str, list[CapturedInsert]] = {}
    for ins in captured_inserts:
        inserts_by_ch.setdefault(ins.channel, []).append(ins)
    for lst in inserts_by_ch.values():
        lst.sort(key=lambda x: x.slot)

    def _ch_inserts(ch: str) -> tuple[tuple[str, str], ...]:
        return tuple((i.s1_spec_key, i.preset_rel_path) for i in inserts_by_ch.get(ch, []))

    lead_l0 = _read_mono(lead_l0_wav)
    n = len(lead_l0)

    def _fit(a: np.ndarray) -> np.ndarray:
        return a[:, :n] if a.shape[1] >= n else np.pad(a, ((0, 0), (0, n - a.shape[1])))

    def _fit_mono(a: np.ndarray) -> np.ndarray:
        return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)))

    inst_p = _fit(_read_stereo(stems_dir / "inst_pocket.wav"))
    out = v8_s1.fresh_dir(Path(out_dir) if out_dir is not None else d / "s1_export")
    media = out / "s1_media"
    media.mkdir(parents=True, exist_ok=True)

    # Write Studio One media files
    p_lead = media / "Vocal_Lead_L0.wav"
    sf.write(str(p_lead), lead_l0 * np.float32(10.0 ** (vbus_resid_db / 20.0)), sr, subtype="FLOAT")

    p_inst = media / "Inst_Pocket.wav"
    sf.write(str(p_inst), (inst_p * g_work).T, sr, subtype="FLOAT")

    p_inst_raw = media / "Inst_Raw_Ref.wav"
    inst_work_wav = stems_dir / "inst_work.wav"
    if inst_work_wav.exists():
        sf.write(str(p_inst_raw), (_fit(_read_stereo(inst_work_wav)) * g_work).T, sr, subtype="FLOAT")

    p_lead_raw = media / "Lead_Raw_Backup.wav"
    lead_raw_wav = stems_dir / "lead_raw_backup.wav"
    if lead_raw_wav.exists():
        sf.write(str(p_lead_raw), _fit_mono(_read_mono(lead_raw_wav)), sr, subtype="FLOAT")

    p_ref = media / "Ref_v10_PreMaster.wav"
    vb_wav = next(d.glob("*VocalBus*.wav"), None)
    if vb_wav is not None:
        ref_sum = inst_p.astype(np.float64) + _fit(_read_stereo(vb_wav)).astype(np.float64)
        sf.write(str(p_ref), (ref_sum * float(g_work)).astype(np.float32).T, sr, subtype="FLOAT")

    # Build Group Bus (Vocal Bus) & Live FX Channels (FX Room, FX Plate, FX Delay, optional FX Doubler)
    uid_vbus = v8_s1._uid()
    sends_meta = bus_info.get("sends") or {}
    fx_channels: list[BusChannelSpec] = []
    lead_sends: list[SendSpec] = []

    fx_defs = [
        ("room", CH_FX_ROOM, "FF42FFC8"),
        ("plate", CH_FX_PLATE, "FF7A8CFF"),
        ("delay", CH_FX_DELAY, "FFFFB84D"),
        ("doubler", CH_FX_DOUBLER, "FFFF66AA"),
    ]
    for key, ch_name, color in fx_defs:
        if ch_name not in inserts_by_ch or key not in sends_meta:
            continue
        uid_fx = v8_s1._uid()
        fader_db = float(np.clip(sends_meta[key].get("fx_fader_db", -12.0), -36.0, 6.0))
        fx_channels.append(
            BusChannelSpec(
                kind="AudioEffectChannel",
                uid=uid_fx,
                label=ch_name,
                color=color,
                gain_db=fader_db,
                dest_uid=uid_vbus,
                dest_label=CH_VOCAL_BUS,
                solo_safe=True,
                inserts=_ch_inserts(ch_name),
            )
        )
        lead_sends.append(SendSpec(dest_uid=uid_fx, dest_label=ch_name, level_db=0.0))

    group_buses = [
        BusChannelSpec(
            kind="AudioGroupChannel",
            uid=uid_vbus,
            label=CH_VOCAL_BUS,
            color="FF4DA6FF",
            gain_db=vbus_fader_db,
            dest_uid=v8_s1.MASTER_UID,
            dest_label=v8_s1.MASTER_LABEL,
            inserts=_ch_inserts(CH_VOCAL_BUS),
        )
    ]

    # Optional macro volume automation envelope on Vocal Lead & Harmony Bus (exact 1:1 breakpoints from chain.py)
    vol_env_bytes: bytes | None = None
    rider_pts = bus_info.get("macro_rider_points") or []
    if len(rider_pts) >= 2:
        t_arr = np.array([p[0] for p in rider_pts], dtype=np.float64)
        db_arr = np.array([p[1] for p in rider_pts], dtype=np.float64)
        if len(rider_pts) > 240:
            simp = v9_auto.simplify_automation_points(t_arr, db_arr, tol_db=0.25, min_dt_s=0.35, max_points=240)
        else:
            simp = [(float(t_arr[i]), float(db_arr[i])) for i in range(len(t_arr))]
        simp_beats = [(t_s * (tempo_bpm / 60.0), db) for t_s, db in simp]
        vol_env_bytes = v9_auto.encode_envelopex(simp_beats)

    tracks: list[LiveTrackSpec] = [
        LiveTrackSpec(
            name=CH_LEAD,
            wav=p_lead,
            color="FFFF5E7E",
            stereo=False,
            gain_db=0.0,
            dest_uid=uid_vbus,
            dest_label=CH_VOCAL_BUS,
            inserts=_ch_inserts(CH_LEAD),
            sends=tuple(lead_sends),
            automation_read=(vol_env_bytes is not None),
            volume_envelopex=vol_env_bytes,
            show_automation=(vol_env_bytes is not None),
        )
    ]

    # Optional Harmony Bus rendered stem track routed cleanly into Vocal Bus with identical macro rider
    harm_wav = stems_dir / "harmony_bus.wav"
    if harm_wav.exists():
        p_harm = media / "Harmony_Bus.wav"
        sf.write(str(p_harm), (_fit(_read_stereo(harm_wav)) * np.float32(10.0 ** (vbus_resid_db / 20.0))).T, sr, subtype="FLOAT")
        tracks.append(
            LiveTrackSpec(
                name="Harmony Bus",
                wav=p_harm,
                color="FFB57BFF",
                stereo=True,
                gain_db=0.0,
                dest_uid=uid_vbus,
                dest_label=CH_VOCAL_BUS,
                automation_read=(vol_env_bytes is not None),
                volume_envelopex=vol_env_bytes,
                show_automation=False,
            )
        )

    tracks.append(
        LiveTrackSpec(
            name="Inst (Pocket)",
            wav=p_inst,
            color="FF52D17C",
            stereo=True,
            gain_db=0.0,
            dest_uid=v8_s1.MASTER_UID,
            dest_label=v8_s1.MASTER_LABEL,
        )
    )

    if p_inst_raw.exists():
        tracks.append(LiveTrackSpec(name="Inst Raw (Ref)", wav=p_inst_raw, color="FF7A8B99", stereo=True, mute=True))
    if p_lead_raw.exists():
        tracks.append(LiveTrackSpec(name="Lead Raw (Backup)", wav=p_lead_raw, color="FF888888", stereo=False, mute=True))
    if p_ref.exists():
        tracks.append(LiveTrackSpec(name="Ref v10 Pre-Master", wav=p_ref, color="FFFFD166", stereo=True, mute=True))

    song_path = out / f"{slug}_{tag}.song"
    write_live_song(
        song_path=song_path,
        tracks=tracks,
        group_buses=group_buses,
        fx_channels=fx_channels,
        presets=captured_presets,
        sr=sr,
        tempo_bpm=tempo_bpm,
        title=f"{rep['song']} ({tag})",
        master_inserts=list(_ch_inserts(CH_MASTER)),
        template=template,
    )
    issues = check_song_v9(song_path, load_presets=load_presets_check)
    return {
        "song": str(song_path),
        "mode": "live",
        "live_inserts_count": len(captured_inserts),
        "check_issues": issues,
    }
