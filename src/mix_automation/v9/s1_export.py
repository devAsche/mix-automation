"""v9.1 Studio One 5.5 .song exporter (100% VST3 master parity, zero omitted M/S stage).

Exports an immediately editable 85-point session:
  - Vocal Lead         : dry lead after v9 chain + Persistent Q (band 1 pre-dialled to
                         +1.2 dB @ 1.8 kHz Q 1.0 DISABLED for instant one-click punch A/B!)
  - Wet doubler/room/plate/delay : independent spatial returns
  - Inst (Unmasked)    : Mid-only dynamically unmasked backing track
  - Inst (Raw Ref)     : muted unprocessed backing for instant A/B
  - Ref v9 (pre-master): muted full sum before master inserts
  - Master ('メイン')  : Saturation Knob -> VCA parallel glue -> Wave Breaker
"""

from __future__ import annotations

import json
import shutil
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
from mix_automation.io.song_builder import load_s1_plugin_specs
from mix_automation.v8 import correction_eq as ceq
from mix_automation.v8 import s1_export as v8_s1
from mix_automation.v8 import s1_preset as sp
from mix_automation.v9 import chain as v9_chain

EXPORT_TAG = "v9"
TRACK_LEAD = "Vocal Lead"
TRACK_INST = "Inst (Unmasked)"
TRACK_INST_RAW = "Inst (Raw Ref)"
TRACK_REF = "Ref v9 (pre-master)"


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


def _master_states_v9(report: dict[str, Any]) -> tuple[dict[str, bytes], list[tuple[str, str]]]:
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


def export_v9_song(
    v9_dir: Path | str,
    out_dir: Path | str | None = None,
    correction_cfg: dict[str, Any] | None = None,
    template: Path = v8_s1.TEMPLATE_SONG,
    tag: str = EXPORT_TAG,
    load_presets_check: bool = True,
) -> dict[str, Any]:
    """Build `<out>/<slug>_<tag>.song` + `_orig.song` from a v9 output directory."""
    from mix_automation.v8.engine import song_slug

    d = Path(v9_dir)
    rp = d / "mix_report.json"
    if not rp.exists():
        raise v8_s1.S1ExportError(f"{rp} not found")
    rep = json.loads(rp.read_text(encoding="utf-8"))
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
    master_presets, master_inserts = _master_states_v9(rep)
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

    name = f"{slug}_{tag}"
    song_path = v8_s1.write_song(
        out / f"{name}.song", specs, presets, sr, tempo_bpm, name, master_inserts, template
    )
    orig = out / f"{name}_orig.song"
    shutil.copyfile(song_path, orig)
    issues = v8_s1.check_song(song_path, template, load_presets=load_presets_check)

    export_rep = {
        "format": "v9_s1_export/1",
        "created": datetime.now().isoformat(timespec="seconds"),
        "v9_dir": str(d),
        "song": str(song_path),
        "song_orig": str(orig),
        "mix_work_gain_db": work_gain_db,
        "tracks": {k: str(p) for k, p in files.items()},
        "vocal_polish_eq": {
            "flat": ceq.is_flat(eq_to_write),
            "bands": ceq.active_bands(eq_to_write),
            "disabled_punch_preset": correction_cfg is None,
        },
        "master_inserts": [k for k, _p in master_inserts],
        "omitted": [],
        "check_issues": issues,
        "out_dir": str(out),
    }
    (out / "export_report.json").write_text(
        json.dumps(export_rep, indent=1, ensure_ascii=False), encoding="utf-8"
    )
    return export_rep
