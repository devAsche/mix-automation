"""v9.4 Studio One 5.5 `.song` exporter — Full Live VST3 Chain + FX Buses + Section Clip Gains.

Supports two export modes:
  1. `live` (default): Places the ENTIRE calibrated v9 VST3 chain live inside Studio One 5.5:
       - `Vocal Lead` (split section clip-gain events, output -> `Vocal Bus`):
           Live inserts in exact order (Persistent Q -> Level Comp 1/2 -> Body Comp ->
           [Optional Color EQ] -> De-esser -> Lead Limiter -> User Polish Persistent Q),
           plus real post-fader Sends to every active FX channel.
       - `Vocal Bus` (AudioGroupChannel -> `メイン`):
           Master-aligned vocal balance fader controlling Lead + all Parallel/Spatial FX together.
       - Live FX Channels (AudioEffectChannel -> `Vocal Bus`, soloSafe=1):
           `FX Parallel Comp`, `FX Mid Saturation`, `FX Doubler`, `FX Room`, `FX Plate`, `FX Delay`,
           each with its real calibrated VST3 + Persistent Q filter chain.
       - `Inst (Unmasked)` (-> `メイン`) + muted `Inst (Raw Ref)`, `Lead (Raw Backup)`, `Ref v9 (pre-master)`.
       - `メイン` Master Bus: Saturation Knob -> Parallel Glue -> Wave Breaker (100% VST3 parity).
  2. `stems` (fallback): Baked dry/wet stems with User Polish Persistent Q + live Master Bus.
"""

from __future__ import annotations

import json
import re
import shutil
import zipfile
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_automation.dsp.vst3_adapter import (
    configure_softube_saturation,
    configure_softube_vca,
    set_vst3_param_strict,
)
from mix_automation.io.song_builder import (
    _db_to_s1_fader_gain,
    _render_fx_slot_xml,
    _replace_channel_inserts,
    load_s1_plugin_specs,
)
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import s1_export as v8_s1
from mix_automation.v8 import s1_preset as sp
from mix_automation.v9 import chain as v9_chain
from mix_automation.v9 import harmony as v9_harmony
from mix_automation.v9 import lead_stems as v9_lead_stems
from mix_automation.v9 import s1_automation as v9_auto
from mix_automation.v9.config import V9_VERSION_TAG
from mix_automation.v9.plugin_slots import (
    CapturedInsert,
    PresetCollector,
    registry_key_for,
)

EXPORT_TAG = V9_VERSION_TAG
NONLINEAR_PARALLEL_FX = frozenset({v9_chain.CH_FX_PAR_COMP, v9_chain.CH_FX_MID_SAT})
TRACK_LEAD = v9_chain.CH_LEAD
TRACK_LEAD_RAW = "Lead (Raw Backup)"
TRACK_INST = "Inst (Unmasked)"
TRACK_INST_RAW = "Inst (Raw Ref)"
TRACK_REF = "Ref v9 (pre-master)"
BUS_VOCAL = "Vocal Bus"

FX_CHANNEL_ORDER: tuple[tuple[str, str], ...] = (
    (v9_chain.CH_FX_PAR_COMP, "FFE74C3C"),
    (v9_chain.CH_FX_MID_SAT, "FFD35400"),
    (v9_chain.CH_FX_DOUBLER, "FF16A085"),
    (v9_chain.CH_FX_ROOM, "FF2980B9"),
    (v9_chain.CH_FX_PLATE, "FF8E44AD"),
    (v9_chain.CH_FX_DELAY, "FF1ABC9C"),
)


@dataclass(frozen=True)
class ClipEventSpec:
    """One split timeline AudioEvent with editable Studio One clip gain."""

    start_s: float
    end_s: float
    gain_db: float
    label: str


@dataclass(frozen=True)
class SendSpec:
    """One post-fader send from a track to an FX channel or sidechain port."""

    dest_uid: str
    dest_label: str
    level_db: float
    dest_port: str = "Input"


@dataclass(frozen=True)
class SendAutomationSpec:
    """Verified Studio One 5.5 Send Level automation lane (`AudioSendSlot/sendlevel`)."""

    title: str
    send_idx: int                # 1-based Send01..SendNN index on target channel
    env_filename: str            # e.g. 'センドレベル_FX_Plate.envelopex'
    envelopex_bytes: bytes
    target_chan_uid: str | None = None  # None -> own track chan_id; else target Group Bus UID
    color: str = "FF42FFC8"


@dataclass(frozen=True)
class LiveTrackSpec:
    """Extended Studio One audio track supporting Mono/Stereo, routing, sends, automation, and split clips."""

    name: str
    wav: Path
    color: str
    stereo: bool = True
    mute: bool = False
    gain_db: float = 0.0
    pan: float = 0.5
    dest_uid: str = v8_s1.MASTER_UID
    dest_label: str = v8_s1.MASTER_LABEL
    inserts: tuple[tuple[str, str], ...] = ()  # (s1_spec_key, preset_path)
    sends: tuple[SendSpec, ...] = ()
    events: tuple[ClipEventSpec, ...] = ()
    automation_read: bool = False
    volume_envelopex: bytes | None = None
    extra_automations: tuple[SendAutomationSpec, ...] = ()
    show_automation: bool = False
    focus_automation_idx: int = 0
    show_volume_lane: bool = False  # open the volume lane under the track


@dataclass(frozen=True)
class BusChannelSpec:
    """Studio One AudioGroupChannel or AudioEffectChannel specification."""

    kind: str  # "AudioGroupChannel" | "AudioEffectChannel"
    uid: str
    label: str
    color: str
    gain_db: float = 0.0
    dest_uid: str = v8_s1.MASTER_UID
    dest_label: str = v8_s1.MASTER_LABEL
    solo_safe: bool = False
    inserts: tuple[tuple[str, str], ...] = ()  # (s1_spec_key, preset_path)
    sends: tuple[SendSpec, ...] = ()
    sc_comp: tuple[str, str, str] | None = None  # (fx_uid, dev_uid, preset_path)
    automation_read: bool = False
    # Group buses only: volume lane of the bus. Studio One keeps it on a folder track bound to the bus (see
    # `_folder_track_xml`); tracks routed to the bus are placed inside that folder.
    volume_envelopex: bytes | None = None


def default_disabled_punch_eq() -> dict[str, Any]:
    """Flat Persistent Q (0 dB effect) with Band 1 pre-set to +1.2 dB @ 1.8 kHz (OFF)."""
    return ceq.validate(
        {
            "format": ceq.FORMAT,
            "voice": ceq.DEFAULT_VOICE,
            "plugin": ceq.PLUGIN,
            "source": {"note": "Disabled optional punch band for one-click A/B in Studio One"},
            "global": {},
            "bands": [
                {
                    "band": 1,
                    "enabled": False,
                    "type": "Peaking",
                    "frequency_hz": 1800.0,
                    "gain_db": 1.2,
                    "q": 1.0,
                    "slope_db_oct": None,
                    "placement": "Stereo",
                    "extra": {},
                }
            ],
        }
    )


def _read_stereo(path: Path) -> np.ndarray:
    a, _ = sf.read(str(path), dtype="float32", always_2d=True)
    a = a.T
    return np.vstack([a, a]) if a.shape[0] == 1 else a


def _read_mono(path: Path) -> np.ndarray:
    a, _ = sf.read(str(path), dtype="float32", always_2d=True)
    return np.mean(a, axis=1, dtype=np.float32)


ROLE_TRACK_COLORS: dict[str, str] = {
    "verse": "FFE67E22",
    "prechorus": "FFE74C3C",
    "chorus": "FFDD6105",
}


def _section_clip_events(report: dict[str, Any], total_dur_s: float) -> tuple[ClipEventSpec, ...]:
    """Build split timeline AudioEvents carrying v9 section balance adjustments (legacy 1-track)."""
    secs = report.get("sections", {})
    table = secs.get("table") or []
    bal_rows = secs.get("balance") or []
    bal_by_lbl = {str(r.get("label")): float(r.get("adjust_db") or 0.0) for r in bal_rows}
    if not table:
        return ()
    out: list[ClipEventSpec] = []
    for row in table:
        t0 = max(0.0, min(float(row.get("t0", 0.0)), total_dur_s))
        t1 = max(t0, min(float(row.get("t1", total_dur_s)), total_dur_s))
        if t1 - t0 < 0.08:
            continue
        lbl = str(row.get("label", "Section"))
        adj = float(np.clip(bal_by_lbl.get(lbl, 0.0), -4.0, 4.0))
        out.append(ClipEventSpec(start_s=t0, end_s=t1, gain_db=adj, label=f"Lead_{lbl}"))
    return tuple(out)


def _role_clip_events(
    report: dict[str, Any], role_name: str, total_dur_s: float
) -> tuple[ClipEventSpec, ...]:
    """Build split timeline AudioEvents belonging strictly to `role_name` with PRE-comp input trim."""
    drive_rows = (report.get("sections") or {}).get("drive") or []
    out: list[ClipEventSpec] = []
    for row in drive_rows:
        if row.get("mix_role") != role_name:
            continue
        t0 = max(0.0, min(float(row.get("t0", 0.0)), total_dur_s))
        t1 = max(t0, min(float(row.get("t1", total_dur_s)), total_dur_s))
        if t1 - t0 < 0.08:
            continue
        lbl = str(row.get("label", role_name))
        pre_trim = float(np.clip(float(row.get("pre_trim_db") or 0.0), -6.0, 6.0))
        out.append(ClipEventSpec(start_s=t0, end_s=t1, gain_db=pre_trim, label=f"{role_name}_{lbl}"))
    return tuple(out)


def _role_send_level_db(
    channel: str,
    role_name: str,
    report: dict[str, Any],
    inserts_by_ch: dict[str, list[CapturedInsert]],
) -> float:
    """Resolve section-specific post-fader send level (dB) from a role track to an FX channel."""
    for ins in inserts_by_ch.get(channel, []):
        rmap = ins.meta.get("role_sends_db")
        if isinstance(rmap, dict) and role_name in rmap:
            return float(np.clip(float(rmap[role_name]), -36.0, 0.0))
    return _live_send_level_db(channel, report, inserts_by_ch)


def _live_send_level_db(
    channel: str,
    report: dict[str, Any],
    inserts_by_ch: dict[str, list[CapturedInsert]],
) -> float:
    """Resolve calibrated post-fader send level (dB) for an FX channel."""
    sp_plan = report.get("space_plan") or {}
    if channel == v9_chain.CH_FX_DOUBLER:
        return float(np.clip(float(sp_plan.get("doubler_send_db", -17.5)), -36.0, 0.0))
    if channel == v9_chain.CH_FX_ROOM:
        return float(np.clip(float(sp_plan.get("room_send_db", -15.0)), -36.0, 0.0))
    if channel == v9_chain.CH_FX_PLATE:
        return float(np.clip(float(sp_plan.get("plate_send_db", -18.5)), -36.0, 0.0))
    if channel == v9_chain.CH_FX_DELAY:
        return float(np.clip(float(sp_plan.get("delay_send_db", -23.0)), -36.0, 0.0))
    # Parallel Comp / Mid Sat carry exact live_send_db inside captured insert metadata
    for ins in inserts_by_ch.get(channel, []):
        if "live_send_db" in ins.meta:
            return float(np.clip(float(ins.meta["live_send_db"]), -36.0, 0.0))
    return -18.0


def _media_track_xml_live(
    t: LiveTrackSpec,
    track_id: str,
    chan_id: str,
    clip_id: str,
    dur_s: float,
    spb: float,
    parent_folder: str | None = None,
) -> str:
    nm, env = v8_s1._attr(t.name), v8_s1._env_dir(t.name)
    ev_blocks: list[str] = []
    if t.events:
        for ev in t.events:
            st_b = ev.start_s / spb
            len_b = max(0.01, (ev.end_s - ev.start_s) / spb)
            lv = _db_to_s1_fader_gain(ev.gain_db)
            ev_blocks.append(
                f'\t\t\t\t\t<AudioEvent clipID="{clip_id}" timeFormat="2" '
                f'start="{st_b:.8f}" offset="{st_b:.8f}" length="{len_b:.8f}" '
                f'name="{v8_s1._attr(ev.label)}" speed="1" transpose="0" tune="0" '
                f'normalize="0" modification="0">\n'
                f'\t\t\t\t\t\t<Attributes x:id="volumeCurve" level="{lv:.8f}"/>\n'
                f"\t\t\t\t\t</AudioEvent>"
            )
    else:
        len_b = dur_s / spb
        ev_blocks.append(
            f'\t\t\t\t\t<AudioEvent clipID="{clip_id}" timeFormat="2" length="{len_b:.8f}" '
            f'name="{nm}" speed="1" transpose="0" tune="0" normalize="0" modification="0">\n'
            f'\t\t\t\t\t\t<Attributes x:id="volumeCurve" level="1"/>\n'
            f"\t\t\t\t\t</AudioEvent>"
        )
    events_xml = "\n".join(ev_blocks)
    trk_fmt = "Stereo" if t.stereo else "Mono"
    if t.extra_automations and t.show_automation:
        arl_attrs = f'focusRegion="{t.focus_automation_idx}" visible="1"'
    elif t.show_volume_lane:
        arl_attrs = 'focusRegion="0" visible="1"'
    elif t.automation_read or t.extra_automations:
        arl_attrs = f'focusRegion="{t.focus_automation_idx}" visible="0"'
    else:
        arl_attrs = 'visible="0"'
    extra_ar_blocks = []
    for sa_sp in t.extra_automations:
        tgt_uid = sa_sp.target_chan_uid if sa_sp.target_chan_uid is not None else chan_id
        extra_ar_blocks.append(
            f'\t\t\t\t\t<AutomationRegion title="{v8_s1._attr(sa_sp.title)}" '
            f'identity="param:///AudioMixer/{tgt_uid}/Sends/Send{sa_sp.send_idx:02d}/sendlevel" '
            f'metaIdentity="AudioSendSlot/sendlevel" color="{sa_sp.color}" mute="0">\n'
            f'\t\t\t\t\t\t<Attributes x:id="attributes" paramVersion="1"/>\n'
            f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/{env}/{v8_s1._attr(sa_sp.env_filename)}"/>\n'
            f"\t\t\t\t\t</AutomationRegion>"
        )
    extra_ar_xml = ("\n" + "\n".join(extra_ar_blocks)) if extra_ar_blocks else ""
    folder_attr = f' parentFolder="{parent_folder}"' if parent_folder else ""
    return (
        f'\t\t\t<MediaTrack mediaType="Audio" tempoFollow="0" materialMode="0" layersFollow="1" '
        f'version="1" trackID="{track_id}"{folder_attr} timeFormat="2" name="{nm}" color="{t.color}">\n'
        f'\t\t\t\t<SpeakerSetup x:id="trackFormat" type="{trk_fmt}"/>\n'
        f'\t\t\t\t<UID x:id="channelID" uid="{chan_id}"/>\n'
        f'\t\t\t\t<Attributes x:id="AutomationRegionList" {arl_attrs}>\n'
        f'\t\t\t\t\t<AutomationRegion title="ボリューム" identity="param:///AudioMixer/{chan_id}/volume" '
        f'metaIdentity="AudioTrackChannel/volume" color="FFFFD829" mute="0">\n'
        f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/{env}/ボリューム.envelopex"/>\n'
        f"\t\t\t\t\t</AutomationRegion>\n"
        f'\t\t\t\t\t<AutomationRegion title="パン" identity="param:///AudioMixer/{chan_id}/pan" '
        f'metaIdentity="AudioTrackChannel/pan" color="FFC7FF3A" mute="0">\n'
        f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/{env}/パン.envelopex"/>\n'
        f"\t\t\t\t\t</AutomationRegion>{extra_ar_xml}\n"
        f"\t\t\t\t</Attributes>\n"
        f'\t\t\t\t<List x:id="Events">\n{events_xml}\n\t\t\t\t</List>\n'
        f"\t\t\t</MediaTrack>"
    )


def _folder_track_xml(b: BusChannelSpec, folder_id: str) -> str:
    """Folder track bound to a group bus, carrying the bus volume / pan lanes.

    This is the form Studio One 5 itself saves for `AudioGroupChannel/volume` automation (checked 2026-12-25 in songs
    saved by 5.0.0.58998 and 5.0.0.59182). The volume scale is the same as on tracks: an `AudioOutputChannel/volume`
    lane in one of them stores 0 dB as 0.3162.
    """
    env = v8_s1._env_dir(b.label)
    lanes = "".join(
        f'\t\t\t\t\t<AutomationRegion title="{title}" identity="param:///AudioMixer/{b.uid}/{param}" '
        f'metaIdentity="AudioGroupChannel/{param}" color="{color}" mute="0">\n'
        f'\t\t\t\t\t\t<Url x:id="points" type="1" url="media:///Envelopes/{env}/{title}.envelopex"/>\n'
        f"\t\t\t\t\t</AutomationRegion>\n"
        for title, param, color in (("ボリューム", "volume", "FFFFD829"), ("パン", "pan", "FFC7FF3A"))
    )
    return (
        f'\t\t\t<FolderTrack version="1" trackID="{folder_id}" timeFormat="2" name="{v8_s1._attr(b.label)}" '
        f'color="{b.color}">\n'
        f'\t\t\t\t<Attributes x:id="AutomationRegionList" focusRegion="0" visible="0">\n{lanes}\t\t\t\t</Attributes>\n'
        f'\t\t\t\t<Attributes x:id="attributes" height="26" expanded="1"/>\n'
        f'\t\t\t\t<UID x:id="channelID" uid="{b.uid}"/>\n'
        f"\t\t\t</FolderTrack>"
    )


def _track_channel_xml_live(
    t: LiveTrackSpec,
    idx: int,
    chan_id: str,
    specs: dict[str, Any],
) -> str:
    slots = [
        _render_fx_slot_xml(i + 1, specs[k], path, stereo_channel=t.stereo)
        for i, (k, path) in enumerate(t.inserts)
    ]
    ins = "\n".join([*slots, '\t\t\t\t\t<Attributes x:id="Presets" pname="デフォルト" dirty="0"/>'])
    send_blocks = [
        f'\t\t\t\t\t<Attributes name="Send{i + 1:02d}" bypass="0" prefader="0" '
        f'level="{_db_to_s1_fader_gain(s.level_db)}" pan="0.5">\n'
        f'\t\t\t\t\t\t<Connection x:id="destination" objectID="{s.dest_uid}/{s.dest_port}" '
        f'friendlyName="{v8_s1._attr(s.dest_label)}"/>\n'
        f"\t\t\t\t\t</Attributes>"
        for i, s in enumerate(t.sends)
    ]
    sends_xml = "\n".join(
        [*send_blocks, '\t\t\t\t\t<Attributes x:id="Presets" pname="デフォルト" dirty="0"/>']
    )
    gain_lin = _db_to_s1_fader_gain(t.gain_db)
    spk = "Stereo" if t.stereo else "Mono"
    auto_mode = 1 if t.automation_read else 0
    pan_val = float(np.clip(t.pan, 0.0, 1.0))
    return (
        f'\t\t\t<AudioTrackChannel gain="{gain_lin}" pan="{pan_val:.4g}" name="Channel{idx:02d}" '
        f'label="{v8_s1._attr(t.name)}" mute="{int(t.mute)}" solo="0" soloSafe="0" color="{t.color}">\n'
        f'\t\t\t\t<SpeakerSetup x:id="speakerType" type="{spk}"/>\n'
        f'\t\t\t\t<UID x:id="uniqueID" uid="{chan_id}"/>\n'
        f'\t\t\t\t<Connection x:id="destination" objectID="{t.dest_uid}/Input" '
        f'friendlyName="{v8_s1._attr(t.dest_label)}"/>\n'
        f'\t\t\t\t<Attributes x:id="Automation" mode="{auto_mode}"/>\n'
        f'\t\t\t\t<Attributes x:id="Inserts">\n{ins}\n\t\t\t\t</Attributes>\n'
        f'\t\t\t\t<Attributes x:id="CueMix">\n\t\t\t\t\t<Attributes x:id="slots" version="1"/>\n\t\t\t\t</Attributes>\n'
        f'\t\t\t\t<Attributes x:id="InputFX" gain="0" invertPhaseL="0" invertPhaseR="0"/>\n'
        f'\t\t\t\t<Attributes x:id="Sends">\n{sends_xml}\n\t\t\t\t</Attributes>\n'
        f"\t\t\t</AudioTrackChannel>"
    )


def _bus_channel_xml(b: BusChannelSpec, idx: int, specs: dict[str, Any]) -> str:
    slots = [
        _render_fx_slot_xml(i + 1, specs[k], path, stereo_channel=True)
        for i, (k, path) in enumerate(b.inserts)
    ]
    if b.sc_comp is not None:
        fx_uid, dev_uid, sc_preset_path = b.sc_comp
        slots.append(
            v9_auto.render_s1_native_sc_comp_slot_xml(
                len(slots) + 1, fx_uid, dev_uid, sc_preset_path
            )
        )
    ins = "\n".join([*slots, '\t\t\t\t\t<Attributes x:id="Presets" pname="デフォルト" dirty="0"/>'])
    gain_lin = _db_to_s1_fader_gain(b.gain_db)
    if b.kind == "AudioGroupChannel":
        bus_send_blocks = [
            f'\t\t\t\t\t<Attributes name="Send{i + 1:02d}" bypass="0" prefader="0" '
            f'level="{_db_to_s1_fader_gain(s.level_db)}" pan="0.5">\n'
            f'\t\t\t\t\t\t<Connection x:id="destination" objectID="{s.dest_uid}/{s.dest_port}" '
            f'friendlyName="{v8_s1._attr(s.dest_label)}"/>\n'
            f"\t\t\t\t\t</Attributes>"
            for i, s in enumerate(b.sends)
        ]
        bus_sends_inner = "\n".join(
            [*bus_send_blocks, '\t\t\t\t\t<Attributes x:id="Presets" pname="デフォルト" dirty="0"/>']
        )
        sends_block = f'\t\t\t\t<Attributes x:id="Sends">\n{bus_sends_inner}\n\t\t\t\t</Attributes>\n'
    else:
        sends_block = ""
    return (
        f'\t\t\t<{b.kind} gain="{gain_lin}" pan="0.5" name="Channel{idx:02d}" '
        f'label="{v8_s1._attr(b.label)}" mute="0" solo="0" soloSafe="{int(b.solo_safe)}" color="{b.color}">\n'
        f'\t\t\t\t<SpeakerSetup x:id="speakerType" type="Stereo"/>\n'
        f'\t\t\t\t<UID x:id="uniqueID" uid="{b.uid}"/>\n'
        f'\t\t\t\t<Connection x:id="destination" objectID="{b.dest_uid}/Input" '
        f'friendlyName="{v8_s1._attr(b.dest_label)}"/>\n'
        f'\t\t\t\t<Attributes x:id="Automation" mode="{int(b.automation_read)}"/>\n'
        f'\t\t\t\t<Attributes x:id="Inserts">\n{ins}\n\t\t\t\t</Attributes>\n'
        f"{sends_block}"
        f'\t\t\t\t<Attributes x:id="CueMix">\n\t\t\t\t\t<Attributes x:id="slots" version="1"/>\n\t\t\t\t</Attributes>\n'
        f'\t\t\t\t<Attributes x:id="InputFX" gain="0" invertPhaseL="0" invertPhaseR="0"/>\n'
        f"\t\t\t</{b.kind}>"
    )


def write_live_song(
    song_path: Path,
    tracks: list[LiveTrackSpec],
    group_buses: list[BusChannelSpec],
    fx_channels: list[BusChannelSpec],
    presets: dict[str, bytes],
    sr: int,
    tempo_bpm: float,
    title: str,
    master_inserts: list[tuple[str, str]],
    template: Path = v8_s1.TEMPLATE_SONG,
) -> Path:
    """Write a complete Studio One 5.5 `.song` with live tracks, group buses, FX sends & master."""
    specs = load_s1_plugin_specs()
    members = sp.read_song_members(template)
    members = {k: v for k, v in members.items() if not k.startswith(("Presets/Channels/", "Envelopes/"))}
    dec = {
        k: members[k].decode("utf-8").replace("\r\n", "\n")
        for k in (
            "Song/song.xml",
            "Song/mediapool.xml",
            "Devices/audiomixer.xml",
            "Devices/mixerconsole.xml",
            "notepad.xml",
            "metainfo.xml",
        )
    }
    spb = 60.0 / max(tempo_bpm, 40.0)
    now = datetime.now().strftime("%Y/%m/%d %H:%M:%S.000")
    durs = [sf.info(str(t.wav)).frames / sr for t in tracks]
    dur = max(durs)
    len_sec = dur + 12.0
    ids = [(v8_s1._uid(), v8_s1._uid(), v8_s1._uid()) for _ in tracks]

    clip_blocks: list[str] = []
    for t, (_tr, _ch, c) in zip(tracks, ids, strict=True):
        cxml = v8_s1._clip_xml(c, t.wav, spb, now)
        if len(t.events) > 1:
            cxml = cxml.replace('useCount="1"', f'useCount="{len(t.events)}"', 1)
        clip_blocks.append(cxml)
    clips = "\n".join(clip_blocks)
    pool = dec["Song/mediapool.xml"].replace(
        '<Attributes x:id="rootFolder"/>',
        f'<Attributes x:id="rootFolder">\n\t\t<MediaFolder name="Audio">\n{clips}\n\t\t</MediaFolder>\n\t</Attributes>',
    )
    pool = v8_s1._sub1(
        r'<Attributes x:id="documentPath" type="1" url="[^"]*"/>',
        f'<Attributes x:id="documentPath" type="1" url="{v8_s1._attr(song_path.resolve().as_uri())}"/>',
        pool,
        "documentPath",
    )

    song = re.sub(r"\t\t\t<MediaTrack .*?</MediaTrack>\n", "", dec["Song/song.xml"], flags=re.DOTALL)
    folders = {b.uid: (v8_s1._uid(), b) for b in group_buses if b.volume_envelopex is not None}
    pending_folders = dict(folders)
    track_blocks: list[str] = []
    for t, (tr, ch, c), d_s in zip(tracks, ids, durs, strict=True):
        if t.dest_uid in pending_folders:
            folder_id, bus = pending_folders.pop(t.dest_uid)
            track_blocks.append(_folder_track_xml(bus, folder_id))
        parent = folders[t.dest_uid][0] if t.dest_uid in folders else None
        track_blocks.append(_media_track_xml_live(t, tr, ch, c, d_s, spb, parent))
    track_blocks += [_folder_track_xml(bus, folder_id) for folder_id, bus in pending_folders.values()]
    mtracks = "\n".join(track_blocks)
    song = v8_s1._sub1(
        r"\t\t</List>\n\t</Attributes>\n</Song>",
        f"{mtracks}\n\t\t</List>\n\t</Attributes>\n</Song>",
        song,
        "track list",
    )
    song = v8_s1._sub1(r'sampleRate="\d+"', f'sampleRate="{sr}"', song, "sampleRate")
    song = v8_s1._set_attr(song, r'(<Attributes x:id="Root"[^>]*? length=")', f"{len_sec:.2f}", "length")
    song = v8_s1._set_attr(
        song,
        r'(<Attributes x:id="envelope">\s*<EnvelopePoint value=")',
        f"{(tempo_bpm - 10.0) / 390.0:.16f}",
        "tempo envelope",
    )
    song = v8_s1._set_attr(song, r'(<TempoMapSegment [^>]*?tempo=")', f"{spb:.16f}", "tempo")
    song = v8_s1._set_attr(song, r'(<MarkerEvent markerType="3" start=")', f"{len_sec / spb:.6f}", "end marker")

    mixer = dec["Devices/audiomixer.xml"]
    track_chans = "\n".join(
        _track_channel_xml_live(t, i + 1, ch, specs)
        for i, (t, (_tr, ch, _c)) in enumerate(zip(tracks, ids, strict=True))
    )
    grp_chans = "\n".join(_bus_channel_xml(b, i + 1, specs) for i, b in enumerate(group_buses))
    fx_chans = "\n".join(_bus_channel_xml(b, i + 1, specs) for i, b in enumerate(fx_channels))
    mixer = v8_s1._replace_group(mixer, "AudioTrack", track_chans + "\n")
    mixer = v8_s1._replace_group(mixer, "AudioGroup", (grp_chans + "\n") if grp_chans else "")
    mixer = v8_s1._replace_group(mixer, "AudioEffect", (fx_chans + "\n") if fx_chans else "")

    mslots = [
        _render_fx_slot_xml(i + 1, specs[k], path, stereo_channel=True)
        for i, (k, path) in enumerate(master_inserts)
    ]
    mixer2 = _replace_channel_inserts(mixer, v8_s1.MASTER_LABEL, mslots, "v9 live master")
    if mslots and mixer2 == mixer:
        raise v8_s1.S1ExportError("template: master inserts not replaced")
    mixer = mixer2

    console = dec["Devices/mixerconsole.xml"]
    keep = re.findall(
        r'\t\t<Section path="([0-9A-F]{32})">\n\t\t\t<Attributes [^>]*order="(\d+)"/>\n\t\t</Section>\n',
        console,
    )
    in_ids = {
        u.strip("{}").replace("-", "")
        for u in re.findall(
            r'<AudioInputChannel [^>]*>\s*<SpeakerSetup[^>]*>\s*<UID x:id="uniqueID" uid="([^"]+)"',
            mixer,
        )
    }
    inputs = sorted((int(o), p) for p, o in keep if p in in_ids)
    all_user_uids = (
        [ch for _tr, ch, _c in ids]
        + [b.uid for b in group_buses]
        + [b.uid for b in fx_channels]
    )
    order = (
        [p for _o, p in inputs]
        + [u.strip("{}").replace("-", "") for u in all_user_uids]
        + [v8_s1.MASTER_UID.strip("{}").replace("-", "")]
    )
    secs = "".join(
        f'\t\t<Section path="{p}">\n\t\t\t<Attributes visible="1" expanded="{int(i >= len(inputs))}" order="{i}"/>\n'
        f"\t\t</Section>\n"
        for i, p in enumerate(order)
    )
    console = v8_s1._sub1(
        r'(<Attributes x:id="channelSettings" version="1">\n).*?(\t</Attributes>)',
        f'<Attributes x:id="channelSettings" version="1">\n{secs}\t</Attributes>',
        console,
        "channelSettings",
    )
    vis = "".join(f'\t\t\t\t<UID uid="{u}"/>\n' for u in all_user_uids)
    console = re.sub(
        r'(<List x:id="visible">\n).*?(\t\t\t</List>)',
        lambda m: m.group(1) + vis + m.group(2),
        console,
        flags=re.DOTALL,
    )

    note_items = re.findall(r'\t<NotepadItem id="([^"]+)" title="([^"]*)" text=""/>\n', dec["notepad.xml"])
    keep_ids = {
        "{" + "-".join([p[:8], p[8:12], p[12:16], p[16:20], p[20:]]) + "}"
        for p in [x for _o, x in inputs]
    }
    keep_ids.add(v8_s1.MASTER_UID)
    items = [f'\t<NotepadItem id="{i}" title="{t_}" text=""/>\n' for i, t_ in note_items if i in keep_ids]
    items += [
        f'\t<NotepadItem id="{tr}" title="{v8_s1._attr(t.name)}" text=""/>\n'
        for t, (tr, _ch, _c) in zip(tracks, ids, strict=True)
    ]
    items += [f'\t<NotepadItem id="{fid}" title="{v8_s1._attr(b.label)}" text=""/>\n' for fid, b in folders.values()]
    notepad = v8_s1._sub1(
        r"(<NotepadData>\n).*?(</NotepadData>)",
        "<NotepadData>\n" + "".join(items) + "</NotepadData>",
        dec["notepad.xml"],
        "notepad",
    )

    meta = dec["metainfo.xml"]
    for key, val in (
        ("Document:Title", title),
        ("Media:Tempo", f"{tempo_bpm:.6f}"),
        ("Media:TrackCount", str(len(tracks))),
        ("Media:Length", f"{len_sec:.2f}"),
        ("Media:SampleRate", str(sr)),
    ):
        meta = re.sub(
            rf'(<Attribute id="{key}" value=")[^"]*',
            lambda m, v=val: m.group(1) + v8_s1._attr(v),
            meta,
            count=1,
        )

    for k, v in (
        ("Song/song.xml", song),
        ("Song/mediapool.xml", pool),
        ("Devices/audiomixer.xml", mixer),
        ("Devices/mixerconsole.xml", console),
        ("notepad.xml", notepad),
        ("metainfo.xml", meta),
    ):
        members[k] = ("\ufeff" + v.lstrip("\ufeff")).replace("\n", "\r\n").encode("utf-8")
    for t in tracks:
        vol_env = t.volume_envelopex if t.volume_envelopex is not None else v8_s1.ENV_VOLUME
        ed = v8_s1._env_dir(t.name)
        members[f"Envelopes/{ed}/ボリューム.envelopex"] = vol_env
        members[f"Envelopes/{ed}/パン.envelopex"] = v8_s1.ENV_PAN
        for sa_sp in t.extra_automations:
            members[f"Envelopes/{ed}/{sa_sp.env_filename}"] = sa_sp.envelopex_bytes
    for _fid, b in folders.values():
        ed = v8_s1._env_dir(b.label)
        if f"Envelopes/{ed}/ボリューム.envelopex" in members:
            raise v8_s1.S1ExportError(f"bus {b.label!r} and a track share the envelope folder {ed!r}")
        members[f"Envelopes/{ed}/ボリューム.envelopex"] = b.volume_envelopex or v8_s1.ENV_VOLUME
        members[f"Envelopes/{ed}/パン.envelopex"] = v8_s1.ENV_PAN
    members.update(presets)
    song_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(song_path, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name, data in members.items():
            z.writestr(name, data)
    return song_path


def check_song_v9(
    song_path: Path | str,
    template: Path = v8_s1.TEMPLATE_SONG,
    *,
    load_presets: bool = False,
) -> list[str]:
    """Comprehensive v9 `.song` integrity verifier: ZIP/XML/URLs/routing/zero JUCE leaks."""
    issues = v8_s1.check_song(song_path, template, load_presets=False)
    m = sp.read_song_members(song_path)

    # 1. Strict zero JUCE wrapper leak check across EVERY .vstpreset
    for name, data in m.items():
        if name.endswith(".vstpreset") and b"<VST3PluginState>" in data:
            issues.append(f"JUCE <VST3PluginState> leaked into {name}")

    # 2. Verify all channel destinations & send/sidechain destinations resolve to real mixer UIDs
    if "Devices/audiomixer.xml" in m:
        mixer = sp.parse_s1_xml(m["Devices/audiomixer.xml"])
        chan_uids: set[str] = set()
        dev_uids: set[str] = set()
        for ch in mixer.iter():
            if ch.tag.endswith("Channel"):
                u = next((e.get("uid") for e in ch if e.get(sp.XID) == "uniqueID"), None)
                if u:
                    chan_uids.add(u)
            elif ch.get(sp.XID) == "deviceData":
                u = next((e.get("uid") for e in ch if e.get(sp.XID) == "uniqueID"), None)
                if u:
                    dev_uids.add(u)
        for conn in mixer.iter("Connection"):
            obj = conn.get("objectID") or ""
            if obj.endswith("/Input"):
                target_uid = obj[:-6]
                if target_uid not in chan_uids:
                    issues.append(f"dangling Connection destination {obj!r} ({conn.get('friendlyName')})")
            elif obj.endswith("/AudioInput01"):
                target_uid = obj[: -len("/AudioInput01")]
                if target_uid not in dev_uids:
                    issues.append(f"dangling Sidechain destination {obj!r} ({conn.get('friendlyName')})")

        # 3. Folder tracks: bound to a real channel, their lanes present, and every child points to one
        songx = sp.parse_s1_xml(m["Song/song.xml"])
        folder_ids = {f.get("trackID") for f in songx.iter("FolderTrack")}
        for f in songx.iter("FolderTrack"):
            ch_uid = next((e.get("uid") for e in f if e.get(sp.XID) == "channelID"), None)
            if ch_uid is not None and ch_uid not in chan_uids:
                issues.append(f"folder {f.get('name')}: channel {ch_uid} not in audiomixer.xml")
            for u in f.iter("Url"):
                ref = (u.get("url") or "").removeprefix("media:///")
                if ref and ref not in m:
                    issues.append(f"folder {f.get('name')}: {ref} not in the .song")
        for t in songx.iter("MediaTrack"):
            parent = t.get("parentFolder")
            if parent is not None and parent not in folder_ids:
                issues.append(f"track {t.get('name')}: parent folder {parent} does not exist")

        if load_presets:
            specs = load_s1_plugin_specs()
            by_class = {s.class_id.upper(): k for k, s in specs.items()}
            for label, slots in sp.channel_inserts(mixer).items():
                for s in slots:
                    data = m.get(s["preset_path"] or "")
                    if data is None:
                        continue
                    cid_u = (s["class_id"] or "").upper()
                    if cid_u == v9_auto.S1_NATIVE_COMP_CID.upper():
                        try:
                            sp.check_class(data, s["class_id"] or "")
                        except Exception as e:  # noqa: BLE001
                            issues.append(f"{label} {s['slot']} ({s['plugin']}): {e}")
                        continue
                    s1_key = by_class.get(cid_u)
                    if s1_key is None:
                        issues.append(f"{label} {s['slot']}: unknown class {s['class_id']}")
                        continue
                    reg_key = registry_key_for(s1_key)
                    try:
                        p = v8_s1._load(reg_key)
                        sp.check_class(data, s["class_id"] or "")
                        sp.load_vstpreset_into(p, data)
                    except Exception as e:  # noqa: BLE001
                        issues.append(f"{label} {s['slot']} ({s['plugin']}): {e}")
    return issues


def _master_states_v9_fallback(report: dict[str, Any]) -> tuple[dict[str, bytes], list[tuple[str, str]]]:
    specs = load_s1_plugin_specs()
    mb = report["mix_bus"]
    prof = report["profile"]
    presets: dict[str, bytes] = {}
    master_inserts: list[tuple[str, str]] = []
    slot = 1

    if mb.get("glue_enabled", True):
        p = v8_s1._load("saturation_knob")
        configure_softube_saturation(
            p, amount=float(prof["master_sat_amount"]), sat_type=v9_chain.MASTER_SAT_TYPE
        )
        path = f"Presets/Channels/{v8_s1.MASTER_LABEL}/{slot} - Saturation Knob.vstpreset"
        presets[path] = sp.vstpreset_from_plugin(p, specs["saturation_knob"].class_id)
        master_inserts.append(("saturation_knob", path))
        slot += 1

        p = v8_s1._load("vca_compressor")
        configure_softube_vca(p, threshold_db=10.0, dry_wet=100.0, **v9_chain.MASTER_GLUE_KW)
        set_vst3_param_strict(p, "compression_db", float(mb["glue_compression_db"]))
        set_vst3_param_strict(p, "dry_wet_wet", float(mb["glue_wet_pct"]))
        path = f"Presets/Channels/{v8_s1.MASTER_LABEL}/{slot} - VCA Compressor.vstpreset"
        presets[path] = sp.vstpreset_from_plugin(p, specs["vca_compressor"].class_id)
        master_inserts.append(("vca_compressor", path))
        slot += 1

    path = f"Presets/Channels/{v8_s1.MASTER_LABEL}/{slot} - Wave Breaker.vstpreset"
    drive_db = float(np.clip(float(mb["pre_gain_db"]), -10.0, 20.0))
    presets[path] = v8_s1.master_states_wb(drive_db)
    master_inserts.append(("wave_breaker", path))
    return presets, master_inserts


def _export_stems_mode(
    d: Path,
    rep: dict[str, Any],
    out_dir: Path | str | None,
    correction_cfg: dict[str, Any] | None,
    template: Path,
    tag: str,
    load_presets_check: bool,
) -> dict[str, Any]:
    """Legacy lightweight stems export (v9.2 compatibility)."""
    from mix_automation.v8.engine import song_slug

    sr = int(rep["sr"])
    tempo_bpm = float(rep.get("tempo_bpm") or 120.0)
    slug = song_slug(rep["song"])
    work_gain_db = float(v8_s1._stage(rep, "mix_work_gain")["gain_db"])
    g = np.float32(10.0 ** (work_gain_db / 20.0))

    stems_dir = d / "stems"
    lead = _read_stereo(stems_dir / "lead_dry.wav")
    n = lead.shape[1]

    def _fit(a: np.ndarray) -> np.ndarray:
        return a[:, :n] if a.shape[1] >= n else np.pad(a, ((0, 0), (0, n - a.shape[1])))

    tracks_audio: dict[str, np.ndarray] = {TRACK_LEAD: lead}
    active_sends: list[str] = []
    for k in v8_s1.SEND_KEYS:
        sp_wav = stems_dir / f"wet_{k}.wav"
        if sp_wav.exists():
            tracks_audio[f"Wet {k}"] = _fit(_read_stereo(sp_wav))
            active_sends.append(k)
    inst_u = _fit(_read_stereo(stems_dir / "inst_unmasked.wav"))
    tracks_audio[TRACK_INST] = inst_u

    ref = np.zeros((2, n), dtype=np.float64)
    for a in tracks_audio.values():
        ref += a
    tracks_audio[TRACK_REF] = ref.astype(np.float32)

    raw_inst_wav = stems_dir / "inst_work.wav"
    if raw_inst_wav.exists():
        tracks_audio[TRACK_INST_RAW] = _fit(_read_stereo(raw_inst_wav))

    out = v8_s1.fresh_dir(Path(out_dir) if out_dir is not None else d / "s1_export")
    media = out / "s1_media"
    media.mkdir(parents=True, exist_ok=True)

    files: dict[str, Path] = {}
    for name, a in tracks_audio.items():
        p = media / f"{v8_s1._env_dir(name)}.wav"
        sf.write(str(p), (a * g).T, sr, subtype="FLOAT")
        files[name] = p

    eq_to_write = correction_cfg if correction_cfg is not None else default_disabled_punch_eq()
    corr = v8_s1.correction_state(eq_to_write)
    corr_path = f"Presets/Channels/{TRACK_LEAD}/1 - Persistent Q.vstpreset"
    master_presets, master_inserts = _master_states_v9_fallback(rep)
    presets = {corr_path: corr, **master_presets}

    specs = [
        v8_s1.TrackSpec(
            TRACK_LEAD, files[TRACK_LEAD], "FFDD6105", inserts=(("persistent_q", corr_path),)
        ),
    ]
    specs += [v8_s1.TrackSpec(f"Wet {k}", files[f"Wet {k}"], "FF16A085") for k in active_sends]
    specs.append(v8_s1.TrackSpec(TRACK_INST, files[TRACK_INST], "FF2D7DD2"))
    if TRACK_INST_RAW in files:
        specs.append(v8_s1.TrackSpec(TRACK_INST_RAW, files[TRACK_INST_RAW], "FF5D6D7E", mute=True))
    specs.append(v8_s1.TrackSpec(TRACK_REF, files[TRACK_REF], "FF7F8C8D", mute=True))

    name = f"{slug}_{tag}_stems" if tag == EXPORT_TAG else f"{slug}_{tag}"
    song_path = v8_s1.write_song(
        out / f"{name}.song", specs, presets, sr, tempo_bpm, name, master_inserts, template
    )
    orig = out / f"{name}_orig.song"
    shutil.copyfile(song_path, orig)
    issues = check_song_v9(song_path, template, load_presets=load_presets_check)

    export_rep = {
        "format": "v9_s1_export/2",
        "mode": "stems",
        "created": datetime.now().isoformat(timespec="seconds"),
        "v9_dir": str(d),
        "song": str(song_path),
        "song_orig": str(orig),
        "mix_work_gain_db": work_gain_db,
        "tracks": {k: str(p) for k, p in files.items()},
        "live_inserts_count": 1 + len(master_inserts),
        "master_inserts": [k for k, _p in master_inserts],
        "omitted": [],
        "check_issues": issues,
        "out_dir": str(out),
    }
    (out / "export_report.json").write_text(
        json.dumps(export_rep, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return export_rep


def export_v9_song(
    v9_dir: Path | str,
    out_dir: Path | str | None = None,
    correction_cfg: dict[str, Any] | None = None,
    template: Path = v8_s1.TEMPLATE_SONG,
    tag: str = EXPORT_TAG,
    mode: str = "live",
    load_presets_check: bool = False,
) -> dict[str, Any]:
    """Build `<out>/<slug>_<tag>.song` + `_orig.song` from a v9 output directory.

    When `mode="live"` and captured `s1_presets/manifest.json` + `stems/lead_pre_chain.wav` exist,
    exports the full real-VST3 Studio One 5.5 live session (Vocal Lead inserts + split section clip
    gains + Vocal Bus + 6 live FX channels + Master Bus). Otherwise falls back to `stems` mode.
    """
    from mix_automation.v8.engine import song_slug

    d = Path(v9_dir)
    rp = d / "mix_report.json"
    if not rp.exists():
        raise v8_s1.S1ExportError(f"{rp} not found")
    rep = json.loads(rp.read_text(encoding="utf-8"))

    presets_dir = d / "s1_presets"
    pre_chain_wav = d / "stems" / "lead_pre_chain.wav"
    want_live = mode.strip().lower() == "live"
    if not want_live or not (presets_dir / "manifest.json").exists() or not pre_chain_wav.exists():
        return _export_stems_mode(d, rep, out_dir, correction_cfg, template, tag, load_presets_check)

    sr = int(rep["sr"])
    tempo_bpm = float(rep.get("tempo_bpm") or 120.0)
    slug = song_slug(rep["song"])
    work_gain_db = float(v8_s1._stage(rep, "mix_work_gain")["gain_db"])
    g_work = np.float32(10.0 ** (work_gain_db / 20.0))
    bal_gain_db = float((rep.get("balance") or {}).get("applied_gain_db", 0.0))

    # Vocal Bus fader carries vocal placement + mix_work_gain so Vocal Lead enters inserts at -18 dBFS
    total_vbus_db = bal_gain_db + work_gain_db
    vbus_fader_db = float(np.clip(total_vbus_db, -24.0, 6.0))
    vbus_resid_db = total_vbus_db - vbus_fader_db

    captured_presets, captured_inserts = PresetCollector.load_from_dir(presets_dir)
    inserts_by_ch: dict[str, list[CapturedInsert]] = {}
    for ins in captured_inserts:
        inserts_by_ch.setdefault(ins.channel, []).append(ins)
    for lst in inserts_by_ch.values():
        lst.sort(key=lambda x: x.slot)

    # Optional explicit user correction_cfg overrides the final User Polish Persistent Q slot(s)
    if correction_cfg is not None:
        for ch_list in inserts_by_ch.values():
            for ins in ch_list:
                if ins.role == "user_polish_eq":
                    captured_presets[ins.preset_rel_path] = v8_s1.correction_state(correction_cfg)

    stems_dir = d / "stems"
    lead_pre_mono = _read_mono(pre_chain_wav)
    n = len(lead_pre_mono)
    dur_s = n / float(sr)

    def _fit(a: np.ndarray) -> np.ndarray:
        return a[:, :n] if a.shape[1] >= n else np.pad(a, ((0, 0), (0, n - a.shape[1])))

    def _fit_mono(a: np.ndarray) -> np.ndarray:
        return a[:n] if len(a) >= n else np.pad(a, (0, n - len(a)))

    inst_u = _fit(_read_stereo(stems_dir / "inst_unmasked.wav"))

    out = v8_s1.fresh_dir(Path(out_dir) if out_dir is not None else d / "s1_export")
    media = out / "s1_media"
    media.mkdir(parents=True, exist_ok=True)

    # Optional unmerged multi-stem lead manifest (prevents baking overlapping main 1/2/3 takes!)
    lead_stems_entries: list[dict[str, Any]] = []
    lead_stems_json_path = d / "v9_lead_stems.json"
    if lead_stems_json_path.exists():
        raw_ls = json.loads(lead_stems_json_path.read_text(encoding="utf-8"))
        lead_stems_entries = raw_ls.get("stems") or []
    active_roles_preview = [
        r
        for r in ((rep.get("sections") or {}).get("active_roles") or [])
        if v9_chain.ROLE_CHANNEL_NAMES.get(r) in inserts_by_ch
    ]
    is_multi_stem_lead = bool(active_roles_preview and len(lead_stems_entries) >= 2)

    files: dict[str, Path] = {}
    # 1. Single-stem Vocal Lead WAV (skipped in multi-stem mode where each unmerged stem has its own WAV)
    if not is_multi_stem_lead:
        p_lead = media / f"{v8_s1._env_dir(TRACK_LEAD)}.wav"
        sf.write(
            str(p_lead),
            lead_pre_mono * np.float32(10.0 ** (vbus_resid_db / 20.0)),
            sr,
            subtype="FLOAT",
        )
        files[TRACK_LEAD] = p_lead

    # 2. Optional baked DSP delay only when user explicitly chose delay="dsp_delay"
    dsp_delay_wav = stems_dir / "wet_delay.wav"
    use_dsp_delay_track = (
        (rep.get("plugin_rack") or {}).get("delay") == "dsp_delay" and dsp_delay_wav.exists()
    )
    if use_dsp_delay_track:
        p_dd = media / "Wet_delay_DSP.wav"
        # Undo balance gain because this track routes through Vocal Bus which applies bal_gain + work_gain
        inv_bal = np.float32(10.0 ** (-bal_gain_db / 20.0))
        sf.write(str(p_dd), (_fit(_read_stereo(dsp_delay_wav)) * inv_bal).T, sr, subtype="FLOAT")
        files["Wet delay (DSP)"] = p_dd

    # 3. Backing & reference tracks (scaled by mix_work_gain so Master sees -14 LUFS)
    p_inst = media / f"{v8_s1._env_dir(TRACK_INST)}.wav"
    sf.write(str(p_inst), (inst_u * g_work).T, sr, subtype="FLOAT")
    files[TRACK_INST] = p_inst

    raw_inst_wav = stems_dir / "inst_work.wav"
    if raw_inst_wav.exists():
        p_ir = media / f"{v8_s1._env_dir(TRACK_INST_RAW)}.wav"
        sf.write(str(p_ir), (_fit(_read_stereo(raw_inst_wav)) * g_work).T, sr, subtype="FLOAT")
        files[TRACK_INST_RAW] = p_ir

    raw_lead_wav = stems_dir / "lead_raw_backup.wav"
    if raw_lead_wav.exists():
        p_lr = media / f"{v8_s1._env_dir(TRACK_LEAD_RAW)}.wav"
        sf.write(str(p_lr), _fit_mono(_read_mono(raw_lead_wav)), sr, subtype="FLOAT")
        files[TRACK_LEAD_RAW] = p_lr

    # Pre-master offline sum for instant solo A/B inside Studio One
    lead_dry_wav = stems_dir / "lead_dry.wav"
    if lead_dry_wav.exists():
        ref_sum = inst_u.astype(np.float64) + _fit(_read_stereo(lead_dry_wav)).astype(np.float64)
        harm_sum_wav = stems_dir / "harmonies_dry_sum.wav"
        if harm_sum_wav.exists():
            ref_sum += _fit(_read_stereo(harm_sum_wav)).astype(np.float64)
        for k in v8_s1.SEND_KEYS:
            sp_w = stems_dir / f"wet_{k}.wav"
            if sp_w.exists():
                ref_sum += _fit(_read_stereo(sp_w)).astype(np.float64)
        p_ref = media / f"{v8_s1._env_dir(TRACK_REF)}.wav"
        sf.write(str(p_ref), (ref_sum.astype(np.float32) * g_work).T, sr, subtype="FLOAT")
        files[TRACK_REF] = p_ref

    # Build Group Bus (`Vocal Bus`) & all active FX Channels routed into `Vocal Bus`
    # (`vbus_spec` is appended AFTER upstream Lead A/B/C & Harmony buses for left-to-right console flow!)
    vbus_uid = v8_s1._uid()
    vbus_inserts = tuple((x.s1_spec_key, x.preset_rel_path) for x in inserts_by_ch.get(BUS_VOCAL, []))
    vbus_spec = BusChannelSpec(
        kind="AudioGroupChannel",
        uid=vbus_uid,
        label=BUS_VOCAL,
        color="FFE67E22",
        gain_db=vbus_fader_db,
        dest_uid=v8_s1.MASTER_UID,
        dest_label=v8_s1.MASTER_LABEL,
        solo_safe=False,
        inserts=vbus_inserts,
    )
    group_buses: list[BusChannelSpec] = []

    fx_channels: list[BusChannelSpec] = []
    fx_uid_by_label: dict[str, str] = {}
    sc_sends: list[SendSpec] = []
    sc_report: dict[str, dict[str, Any]] = {}
    lead_sends: list[SendSpec] = []
    active_roles = [
        r
        for r in ((rep.get("sections") or {}).get("active_roles") or [])
        if v9_chain.ROLE_CHANNEL_NAMES.get(r) in inserts_by_ch
    ]
    is_3sec_mode = bool(active_roles)

    for fx_label, fx_color in FX_CHANNEL_ORDER:
        fx_ins_list = inserts_by_ch.get(fx_label, [])
        if not fx_ins_list:
            continue
        fx_uid = v8_s1._uid()
        fx_uid_by_label[fx_label] = fx_uid
        target_level_db = _live_send_level_db(fx_label, rep, inserts_by_ch)
        meta_fx_fader = next(
            (float(ins.meta["fx_fader_db"]) for ins in fx_ins_list if "fx_fader_db" in ins.meta),
            None,
        )
        if fx_label in NONLINEAR_PARALLEL_FX:
            send_db = 0.0
            fx_fader_db = target_level_db if meta_fx_fader is None else float(np.clip(meta_fx_fader, -24.0, 6.0))
        elif meta_fx_fader is not None:
            send_db = -6.0
            fx_fader_db = float(np.clip(meta_fx_fader, -24.0, 6.0))
        else:
            send_db = target_level_db
            fx_fader_db = 0.0

        # Attach live Studio One native Sidechain Compressor when sc_duck metadata is present
        sc_comp_spec: tuple[str, str, str] | None = None
        sc_meta = next((ins.meta.get("sc_duck") for ins in fx_ins_list if ins.meta.get("sc_duck")), None)
        if isinstance(sc_meta, dict):
            sc_slot_idx = len(fx_ins_list) + 1
            sc_fx_uid = v8_s1._uid()
            sc_dev_uid = v8_s1._uid()
            sc_preset_path = f"Presets/Channels/{fx_label}/{sc_slot_idx} - Compressor.fxpreset"
            captured_presets[sc_preset_path] = v9_auto.render_s1_native_compressor_fxpreset(
                threshold_db=float(sc_meta.get("threshold_db", -26.0)),
                ratio=float(sc_meta.get("ratio", 8.0)),
                attack_ms=float(sc_meta.get("attack_ms", 6.0)),
                release_ms=float(sc_meta.get("release_ms", 140.0)),
            )
            sc_comp_spec = (sc_fx_uid, sc_dev_uid, sc_preset_path)
            sc_sends.append(
                SendSpec(
                    dest_uid=sc_dev_uid,
                    dest_label=f"{fx_label} · インサート · {sc_slot_idx} - Compressor/SC",
                    level_db=0.0,
                    dest_port="AudioInput01",
                )
            )
            sc_report[fx_label] = {"slot": sc_slot_idx, **sc_meta}

        fx_channels.append(
            BusChannelSpec(
                kind="AudioEffectChannel",
                uid=fx_uid,
                label=fx_label,
                color=fx_color,
                gain_db=fx_fader_db,
                dest_uid=vbus_uid,
                dest_label=BUS_VOCAL,
                solo_safe=True,
                inserts=tuple((x.s1_spec_key, x.preset_rel_path) for x in fx_ins_list),
                sc_comp=sc_comp_spec,
            )
        )
        lead_sends.append(SendSpec(dest_uid=fx_uid, dest_label=fx_label, level_db=send_db))

    master_inserts = [
        (x.s1_spec_key, x.preset_rel_path) for x in inserts_by_ch.get(v8_s1.MASTER_LABEL, [])
    ]

    # Optional phrase/word-level backing-coupled volume automation breakpoints (1:1 .envelopex!)
    role_auto_s_db: dict[str, list[tuple[float, float]]] = {}
    auto_json_path = d / "v9_phrase_automation.json"
    if auto_json_path.exists():
        raw_auto = json.loads(auto_json_path.read_text(encoding="utf-8"))
        for rk, pts in (raw_auto.get("role_breakpoints_s_db") or {}).items():
            if isinstance(pts, list) and len(pts) >= 2:
                role_auto_s_db[str(rk)] = [(float(p[0]), float(p[1])) for p in pts]
    spb = 60.0 / max(tempo_bpm, 40.0)

    # Optional backing-coupled space break send automation (`FX Plate` / `FX Delay` / `FX Room`)
    space_delta_s_db: dict[str, list[tuple[float, float]]] = {}
    space_auto_path = d / "v9_space_automation.json"
    if space_auto_path.exists():
        raw_sa = json.loads(space_auto_path.read_text(encoding="utf-8"))
        for ch_k, pts in (raw_sa.get("channel_delta_s_db") or {}).items():
            if isinstance(pts, list) and len(pts) >= 2:
                space_delta_s_db[str(ch_k)] = [(float(p[0]), float(p[1])) for p in pts]

    def _build_send_auto_lanes(
        sends_list: list[SendSpec], target_uid: str | None
    ) -> tuple[SendAutomationSpec, ...]:
        lanes: list[SendAutomationSpec] = []
        color_map = {
            v9_chain.CH_FX_PLATE: "FF42FFC8",
            v9_chain.CH_FX_DELAY: "FF5CE1E6",
            v9_chain.CH_FX_ROOM: "FF82B1FF",
        }
        # Put FX Plate first so focusRegion=2 opens directly on the primary break reverb curve!
        order_pref = (v9_chain.CH_FX_PLATE, v9_chain.CH_FX_DELAY, v9_chain.CH_FX_ROOM)
        for fx_lbl in order_pref:
            deltas = space_delta_s_db.get(fx_lbl)
            if not deltas:
                continue
            match = next(
                (
                    (idx_s + 1, s)
                    for idx_s, s in enumerate(sends_list)
                    if s.dest_label == fx_lbl and s.dest_port == "Input"
                ),
                None,
            )
            if match is None:
                continue
            send_idx, send_sp = match
            pts_beats = [
                (t_s / spb, float(np.clip(send_sp.level_db + d_db, -60.0, 6.0)))
                for t_s, d_db in deltas
            ]
            env_bytes = v9_auto.encode_envelopex(pts_beats)
            tag_fx = v8_s1._env_dir(fx_lbl)
            lanes.append(
                SendAutomationSpec(
                    title=f"センドレベル ({fx_lbl})",
                    send_idx=send_idx,
                    env_filename=f"センドレベル_{tag_fx}.envelopex",
                    envelopex_bytes=env_bytes,
                    target_chan_uid=target_uid,
                    color=color_map.get(fx_lbl, "FF42FFC8"),
                )
            )
        return tuple(lanes)

    live_tracks: list[LiveTrackSpec] = []
    role_sends_report: dict[str, list[dict[str, Any]]] = {}
    auto_points_report: dict[str, int] = {}
    space_auto_report: dict[str, list[str]] = {}
    multi_stem_report: list[dict[str, Any]] = []
    if is_multi_stem_lead:
        role_faders = (rep.get("sections") or {}).get("role_faders_db") or {}
        # Write each unmerged original main stem WAV ONCE into s1_media/ (pure single-take Mono!)
        stem_media_wavs: dict[int, Path] = {}
        for entry in lead_stems_entries:
            s_idx = int(entry.get("index", 0))
            s_tag = str(entry.get("tag") or f"main_{s_idx}")
            pre_src = Path(str(entry.get("pre_wav") or ""))
            if not pre_src.exists():
                pre_src = stems_dir / f"lead_stem_{s_idx:02d}_pre.wav"
            if not pre_src.exists():
                continue
            s_mono = _fit_mono(_read_mono(pre_src))
            slug_tag = v8_s1._env_dir(s_tag)
            wav_stem_name = f"Lead_{s_idx:02d}_{slug_tag}" if slug_tag else f"Lead_{s_idx:02d}"
            p_stem = media / f"{wav_stem_name}.wav"
            sf.write(
                str(p_stem),
                s_mono * np.float32(10.0 ** (vbus_resid_db / 20.0)),
                sr,
                subtype="FLOAT",
            )
            stem_media_wavs[s_idx] = p_stem
            files[f"Lead Stem [{s_idx}] ({s_tag})"] = p_stem

        for rname in active_roles:
            ch_lbl = v9_chain.ROLE_CHANNEL_NAMES[rname]
            r_ins = tuple((x.s1_spec_key, x.preset_rel_path) for x in inserts_by_ch.get(ch_lbl, []))
            r_sends: list[SendSpec] = []
            for fx_label, _fx_col in FX_CHANNEL_ORDER:
                if fx_label not in fx_uid_by_label:
                    continue
                lv_db = _role_send_level_db(fx_label, rname, rep, inserts_by_ch)
                r_sends.append(
                    SendSpec(dest_uid=fx_uid_by_label[fx_label], dest_label=fx_label, level_db=lv_db)
                )
            r_sends.extend(sc_sends)
            role_sends_report[ch_lbl] = [
                {"dest": s.dest_label, "level_db": round(s.level_db, 2), "port": s.dest_port}
                for s in r_sends
            ]

            role_fdr_db = float(np.clip(float(role_faders.get(rname, 0.0)), -12.0, 6.0))
            role_bus_uid = v8_s1._uid()
            role_send_autos = _build_send_auto_lanes(r_sends, target_uid=role_bus_uid)
            group_buses.append(
                BusChannelSpec(
                    kind="AudioGroupChannel",
                    uid=role_bus_uid,
                    label=ch_lbl,
                    color=ROLE_TRACK_COLORS.get(rname, "FFDD6105"),
                    gain_db=role_fdr_db,
                    dest_uid=vbus_uid,
                    dest_label=BUS_VOCAL,
                    solo_safe=False,
                    inserts=r_ins,
                    sends=tuple(r_sends),
                    automation_read=bool(role_send_autos),
                )
            )

            # Child lanes receive delta automation centered around 0.0 dB (Section Bus holds role_fdr_db)
            pts_s = role_auto_s_db.get(rname)
            delta_env_bytes: bytes | None = None
            auto_on = False
            if pts_s:
                pts_beats = [(t_s / spb, db_v - role_fdr_db) for t_s, db_v in pts_s]
                delta_env_bytes = v9_auto.encode_envelopex(pts_beats)
                auto_on = True

            short_r = v9_lead_stems.ROLE_SHORT_PREFIX.get(rname, "Lead")
            attached_bus_send_auto = False
            for entry in lead_stems_entries:
                s_idx = int(entry.get("index", 0))
                if s_idx not in stem_media_wavs:
                    continue
                role_clips = [
                    ClipEventSpec(
                        start_s=max(0.0, min(float(c["start_s"]), dur_s)),
                        end_s=max(0.0, min(float(c["end_s"]), dur_s)),
                        gain_db=float(np.clip(float(c.get("pre_trim_db", 0.0)), -6.0, 6.0)),
                        label=str(c.get("label") or f"{rname}_{s_idx}"),
                    )
                    for c in (entry.get("clips") or [])
                    if c.get("role") == rname and float(c["end_s"]) - float(c["start_s"]) >= 0.08
                ]
                if not role_clips:
                    continue
                s_tag = str(entry.get("tag") or f"main {s_idx}")
                lane_name = f"{short_r} [{s_idx}] {s_tag}"
                if auto_on and pts_s:
                    auto_points_report[lane_name] = len(pts_s)
                lane_send_autos: tuple[SendAutomationSpec, ...] = ()
                show_send_auto = False
                if role_send_autos and not attached_bus_send_auto:
                    lane_send_autos = role_send_autos
                    show_send_auto = True
                    attached_bus_send_auto = True
                    space_auto_report[lane_name] = [x.title for x in role_send_autos]
                live_tracks.append(
                    LiveTrackSpec(
                        name=lane_name,
                        wav=stem_media_wavs[s_idx],
                        color=ROLE_TRACK_COLORS.get(rname, "FFDD6105"),
                        stereo=False,
                        gain_db=0.0,
                        dest_uid=role_bus_uid,
                        dest_label=ch_lbl,
                        inserts=(),
                        sends=(),
                        events=tuple(role_clips),
                        automation_read=auto_on,
                        volume_envelopex=delta_env_bytes,
                        extra_automations=lane_send_autos,
                        show_automation=show_send_auto,
                        focus_automation_idx=2 if lane_send_autos else 0,
                    )
                )
                multi_stem_report.append(
                    {
                        "track": lane_name,
                        "dest_bus": ch_lbl,
                        "source_file": entry.get("source_file"),
                        "clips": len(role_clips),
                    }
                )
    elif is_3sec_mode:
        role_faders = (rep.get("sections") or {}).get("role_faders_db") or {}
        for rname in active_roles:
            ch_lbl = v9_chain.ROLE_CHANNEL_NAMES[rname]
            r_ins = tuple((x.s1_spec_key, x.preset_rel_path) for x in inserts_by_ch.get(ch_lbl, []))
            r_sends: list[SendSpec] = []
            for fx_label, _fx_col in FX_CHANNEL_ORDER:
                if fx_label not in fx_uid_by_label:
                    continue
                lv_db = _role_send_level_db(fx_label, rname, rep, inserts_by_ch)
                r_sends.append(
                    SendSpec(dest_uid=fx_uid_by_label[fx_label], dest_label=fx_label, level_db=lv_db)
                )
            # Wire live sidechain key sends from every Lead section track to FX Plate/Delay/Room
            r_sends.extend(sc_sends)
            role_sends_report[ch_lbl] = [
                {"dest": s.dest_label, "level_db": round(s.level_db, 2), "port": s.dest_port}
                for s in r_sends
            ]

            pts_s = role_auto_s_db.get(rname)
            vol_env_bytes: bytes | None = None
            auto_on = False
            if pts_s:
                pts_beats = [(t_s / spb, db_v) for t_s, db_v in pts_s]
                vol_env_bytes = v9_auto.encode_envelopex(pts_beats)
                auto_on = True
                auto_points_report[ch_lbl] = len(pts_beats)

            send_autos_single = _build_send_auto_lanes(r_sends, target_uid=None)
            if send_autos_single:
                space_auto_report[ch_lbl] = [x.title for x in send_autos_single]
            live_tracks.append(
                LiveTrackSpec(
                    name=ch_lbl,
                    wav=files[TRACK_LEAD],
                    color=ROLE_TRACK_COLORS.get(rname, "FFDD6105"),
                    stereo=False,
                    gain_db=float(np.clip(float(role_faders.get(rname, 0.0)), -12.0, 6.0)),
                    dest_uid=vbus_uid,
                    dest_label=BUS_VOCAL,
                    inserts=r_ins,
                    sends=tuple(r_sends),
                    events=_role_clip_events(rep, rname, dur_s),
                    automation_read=auto_on or bool(send_autos_single),
                    volume_envelopex=vol_env_bytes,
                    extra_automations=send_autos_single,
                    show_automation=bool(send_autos_single),
                    focus_automation_idx=2 if send_autos_single else 0,
                )
            )
    else:
        lead_inserts = tuple(
            (x.s1_spec_key, x.preset_rel_path) for x in inserts_by_ch.get(TRACK_LEAD, [])
        )
        live_tracks.append(
            LiveTrackSpec(
                name=TRACK_LEAD,
                wav=files[TRACK_LEAD],
                color="FFDD6105",
                stereo=False,
                gain_db=0.0,
                dest_uid=vbus_uid,
                dest_label=BUS_VOCAL,
                inserts=lead_inserts,
                sends=(*lead_sends, *sc_sends),
                events=_section_clip_events(rep, dur_s),
            )
        )
    if use_dsp_delay_track:
        live_tracks.append(
            LiveTrackSpec(
                name="Wet delay (DSP)",
                wav=files["Wet delay (DSP)"],
                color="FF1ABC9C",
                gain_db=0.0,
                dest_uid=vbus_uid,
                dest_label=BUS_VOCAL,
            )
        )

    # Individual live Harmony / Sub-Octave / Double / Choir tracks routed into Harmony Bus -> Vocal Bus
    aux_tracks_report: list[dict[str, Any]] = []
    aux_json_path = d / "v9_aux_tracks.json"
    if aux_json_path.exists():
        raw_aux = json.loads(aux_json_path.read_text(encoding="utf-8"))
        aux_entries = raw_aux.get("tracks") or []
        if aux_entries:
            hbus_uid = v8_s1._uid()
            group_buses.append(
                BusChannelSpec(
                    kind="AudioGroupChannel",
                    uid=hbus_uid,
                    label=v9_harmony.BUS_HARMONY,
                    color="FF9B59B6",
                    gain_db=0.0,
                    dest_uid=vbus_uid,
                    dest_label=BUS_VOCAL,
                    solo_safe=False,
                )
            )
            for idx_a, entry in enumerate(aux_entries, start=1):
                ch_name = str(entry.get("channel") or f"Harm{idx_a}")
                pre_wav_src = Path(str(entry.get("pre_wav") or ""))
                if not pre_wav_src.exists():
                    pre_wav_src = stems_dir / f"aux_{idx_a:02d}_pre.wav"
                if not pre_wav_src.exists():
                    continue
                aux_mono = _fit_mono(_read_mono(pre_wav_src))
                p_aux = media / f"{v8_s1._env_dir(ch_name)}.wav"
                sf.write(
                    str(p_aux),
                    aux_mono * np.float32(10.0 ** (vbus_resid_db / 20.0)),
                    sr,
                    subtype="FLOAT",
                )
                files[ch_name] = p_aux

                aux_ins = tuple(
                    (x.s1_spec_key, x.preset_rel_path) for x in inserts_by_ch.get(ch_name, [])
                )
                aux_sends: list[SendSpec] = []
                if v9_chain.CH_FX_ROOM in fx_uid_by_label and "room_send_db" in entry:
                    aux_sends.append(
                        SendSpec(
                            dest_uid=fx_uid_by_label[v9_chain.CH_FX_ROOM],
                            dest_label=v9_chain.CH_FX_ROOM,
                            level_db=float(np.clip(float(entry["room_send_db"]), -36.0, 0.0)),
                        )
                    )
                if v9_chain.CH_FX_PLATE in fx_uid_by_label and "plate_send_db" in entry:
                    aux_sends.append(
                        SendSpec(
                            dest_uid=fx_uid_by_label[v9_chain.CH_FX_PLATE],
                            dest_label=v9_chain.CH_FX_PLATE,
                            level_db=float(np.clip(float(entry["plate_send_db"]), -36.0, 0.0)),
                        )
                    )

                role = str(entry.get("role") or "melodic_harm")
                pan_lr = float(np.clip(float(entry.get("pan_lr", 0.0)), -1.0, 1.0))
                pan_s1 = round(0.5 + 0.5 * pan_lr, 4)
                fader_db = float(np.clip(float(entry.get("fader_db", -10.0)), -28.0, 6.0))
                live_tracks.append(
                    LiveTrackSpec(
                        name=ch_name,
                        wav=p_aux,
                        color=v9_harmony.AUX_ROLE_COLORS.get(role, "FF9B59B6"),
                        stereo=False,
                        gain_db=fader_db,
                        pan=pan_s1,
                        dest_uid=hbus_uid,
                        dest_label=v9_harmony.BUS_HARMONY,
                        inserts=aux_ins,
                        sends=tuple(aux_sends),
                    )
                )
                aux_tracks_report.append(
                    {
                        "channel": ch_name,
                        "role": role,
                        "median_semitones": entry.get("median_semitones"),
                        "pan_lr": pan_lr,
                        "pan_s1": pan_s1,
                        "fader_db": round(fader_db, 2),
                        "inserts": [x.plugin_display_name for x in inserts_by_ch.get(ch_name, [])],
                        "sends": [
                            {"dest": s.dest_label, "level_db": round(s.level_db, 2)}
                            for s in aux_sends
                        ],
                    }
                )

    live_tracks.append(
        LiveTrackSpec(
            name=TRACK_INST,
            wav=files[TRACK_INST],
            color="FF2D7DD2",
        )
    )
    if TRACK_INST_RAW in files:
        live_tracks.append(
            LiveTrackSpec(
                name=TRACK_INST_RAW,
                wav=files[TRACK_INST_RAW],
                color="FF5D6D7E",
                mute=True,
            )
        )
    if TRACK_LEAD_RAW in files:
        live_tracks.append(
            LiveTrackSpec(
                name=TRACK_LEAD_RAW,
                wav=files[TRACK_LEAD_RAW],
                color="FF6C7A89",
                stereo=False,
                mute=True,
            )
        )
    if TRACK_REF in files:
        live_tracks.append(
            LiveTrackSpec(
                name=TRACK_REF,
                wav=files[TRACK_REF],
                color="FF7F8C8D",
                mute=True,
            )
        )

    group_buses.append(vbus_spec)

    has_sc = bool(sc_report)
    has_auto = bool(auto_points_report)
    has_harm = bool(aux_tracks_report)
    if is_3sec_mode:
        suffix = "live_3sec_sc_auto" if (has_sc and has_auto) else "live_3sec_mono"
    else:
        suffix = "live_mono"
    if is_multi_stem_lead:
        suffix += "_multilead"
    if has_harm:
        suffix += "_harm"
    name = f"{slug}_{tag}_{suffix}" if tag == EXPORT_TAG else f"{slug}_{tag}"
    song_path = write_live_song(
        out / f"{name}.song",
        live_tracks,
        group_buses,
        fx_channels,
        captured_presets,
        sr,
        tempo_bpm,
        name,
        master_inserts,
        template,
    )
    orig = out / f"{name}_orig.song"
    shutil.copyfile(song_path, orig)
    issues = check_song_v9(song_path, template, load_presets=load_presets_check)

    export_rep = {
        "format": "v9_s1_export/4" if (has_sc or has_auto) else ("v9_s1_export/3" if is_3sec_mode else "v9_s1_export/2"),
        "mode": "live_3sec" if is_3sec_mode else "live",
        "created": datetime.now().isoformat(timespec="seconds"),
        "v9_dir": str(d),
        "song": str(song_path),
        "song_orig": str(orig),
        "mix_work_gain_db": work_gain_db,
        "vocal_bus_fader_db": round(vbus_fader_db, 3),
        "vocal_bus_inserts": [x.plugin_display_name for x in inserts_by_ch.get(BUS_VOCAL, [])],
        "plugin_rack": rep.get("plugin_rack"),
        "tracks": {k: str(p) for k, p in files.items()},
        "lead_inserts": (
            [x.plugin_display_name for x in inserts_by_ch.get(v9_chain.ROLE_CHANNEL_NAMES[active_roles[0]], [])]
            if is_3sec_mode
            else [x.plugin_display_name for x in inserts_by_ch.get(TRACK_LEAD, [])]
        ),
        "lead_tracks": (
            {
                v9_chain.ROLE_CHANNEL_NAMES[r]: [
                    x.plugin_display_name
                    for x in inserts_by_ch.get(v9_chain.ROLE_CHANNEL_NAMES[r], [])
                ]
                for r in active_roles
            }
            if is_3sec_mode
            else {TRACK_LEAD: [x.plugin_display_name for x in inserts_by_ch.get(TRACK_LEAD, [])]}
        ),
        "fx_channels": {
            b.label: [
                *[x.plugin_display_name for x in inserts_by_ch.get(b.label, [])],
                *(["Compressor (Native SC)"] if b.sc_comp is not None else []),
            ]
            for b in fx_channels
        },
        "sidechain_ducking": sc_report,
        "phrase_automation_points": auto_points_report,
        "space_send_automation": space_auto_report,
        "multi_stem_lead_tracks": multi_stem_report,
        "harmony_bus_tracks": aux_tracks_report,
        "lead_sends": (
            role_sends_report
            if is_3sec_mode
            else [{"dest": s.dest_label, "level_db": round(s.level_db, 2), "port": s.dest_port} for s in lead_sends]
        ),
        "fx_faders_db": {b.label: round(b.gain_db, 2) for b in fx_channels},
        "section_clip_events": sum(len(t.events) for t in live_tracks if not t.stereo and not t.mute),
        "master_inserts": [x.plugin_display_name for x in inserts_by_ch.get(v8_s1.MASTER_LABEL, [])],
        "live_inserts_count": len(captured_inserts) + len(sc_report),
        "omitted": [],
        "check_issues": issues,
        "out_dir": str(out),
    }
    (out / "export_report.json").write_text(
        json.dumps(export_rep, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return export_rep
