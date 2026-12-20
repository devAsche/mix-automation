"""`mix-auto harmony-check`: per-note harmony interval report, Studio One markers, MIDI guide, optional fix.

Read-only on the inputs: the user's .song is never modified (markers go into a new copy next to it),
corrected harmonies and a ready-to-render input folder are written under ``out_dir``.
"""

from __future__ import annotations

import csv
import json
import re
import shutil
import zipfile
from dataclasses import dataclass
from pathlib import Path
from xml.sax.saxutils import quoteattr

import numpy as np
import soundfile as sf

from mix_automation.v11.engine import load_song_audio_pair
from mix_automation.v11_2 import constants as K2
from mix_automation.v11_2.harmony import discover_harmony_lanes
from mix_automation.v11_2.harmony_pitch import (
    FLAGGED,
    Key,
    NoteCheck,
    check_lane,
    correct_lane,
    detect_key,
    fuse_lead_pitch,
    lane_scale_steps,
    note_name,
    pitch_track_midi,
)
from mix_automation.v11_2.syllables import segment_syllables

VERDICT_JA = {
    "off_scale": "スケール外",
    "wrong_interval": "音程違い",
    "out_of_tune": "ピッチずれ",
    "lead_unclear": "リード不明確",
    "ok": "OK",
    "no_lead": "OK（リードなし）",
}
TICKS_PER_BEAT = 480


@dataclass
class HarmonyCheckResult:
    key: Key
    key_source: str
    lanes: dict[str, dict]
    checks: list[NoteCheck]
    report_md: Path
    marker_song: Path | None
    fixed_input_dir: Path | None


def _song_tempo(song_path: Path) -> tuple[float, int]:
    """(seconds per beat, beats per bar) from a Studio One .song."""
    s = zipfile.ZipFile(song_path).read("Song/song.xml").decode("utf-8")
    spb = float(re.search(r'<TempoMapSegment[^>]*tempo="([^"]+)"', s).group(1))
    num = re.search(r'<TimeSignatureMapSegment[^>]*numerator="(\d+)"', s)
    return spb, int(num.group(1)) if num else 4


def _bar_beat(t: float, spb: float, per_bar: int) -> str:
    beats = t / spb
    return f"{int(beats // per_bar) + 1}:{beats % per_bar + 1:.2f}"


def _mmss(t: float) -> str:
    return f"{int(t // 60)}:{t % 60:05.2f}"


def write_marker_song(song_path: Path, checks: list[NoteCheck], spb: float) -> Path:
    """Copy of the .song with one marker per flagged harmony note (the original is left untouched)."""
    out = song_path.with_name(song_path.stem + "_ハモ判定.song")
    i = 2
    while out.exists():
        out = song_path.with_name(f"{song_path.stem}_ハモ判定_{i:02d}.song")
        i += 1
    zin = zipfile.ZipFile(song_path)
    xml = zin.read("Song/song.xml").decode("utf-8")
    lines = []
    for c in checks:
        if c.verdict not in FLAGGED:
            continue
        label = f"{c.lane} {c.syllable}音目 {note_name(c.harm_midi)}→{note_name(c.target)} {c.correction_st:+.2f}半音 {VERDICT_JA[c.verdict]}"
        lines.append(f'\t\t\t\t<MarkerEvent start="{max(0.0, c.start_s / spb):.6f}" timeFormat="2" name={quoteattr(label)}/>')
    start_tag = re.search(r"<MarkerEvent markerType=\"2\"[^>]*/>", xml)
    if start_tag is None:
        raise ValueError("no start marker in the song's MarkerTrack")
    xml = xml[: start_tag.end()] + "\n" + "\n".join(lines) + xml[start_tag.end() :]
    xml = re.sub(r'(<MarkerTrack[^>]*>\s*<Attributes x:id="attributes" hidden=")1(")', r"\g<1>0\2", xml, count=1)
    with zipfile.ZipFile(out, "w") as zout:
        for info in zin.infolist():
            data = xml.encode("utf-8") if info.filename == "Song/song.xml" else zin.read(info.filename)
            zout.writestr(info, data)
    return out


def write_midi_guide(path: Path, checks: list[NoteCheck], spb: float, lanes: list[str]) -> None:
    import mido

    mf = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    meta = mido.MidiTrack()
    meta.append(mido.MetaMessage("set_tempo", tempo=round(spb * 1e6), time=0))
    mf.tracks.append(meta)
    for lane in lanes:
        tr = mido.MidiTrack()
        # MIDI meta text is Latin-1: ASCII names only
        tr.append(mido.MetaMessage("track_name", name=f"{lane} target", time=0))
        events: list[tuple[int, int, object]] = []
        for c in checks:
            if c.lane != lane:
                continue
            a = round(c.start_s / spb * TICKS_PER_BEAT)
            b = max(a + 1, round(c.end_s / spb * TICKS_PER_BEAT))
            vel = 110 if c.verdict in FLAGGED else 70
            events.append((a, 1, mido.Message("note_on", note=int(c.target), velocity=vel)))
            events.append((b, 0, mido.Message("note_off", note=int(c.target), velocity=0)))
            if c.verdict in FLAGGED:
                events.append((a, 2, mido.MetaMessage("marker", text=f"{lane} {c.verdict} {c.correction_st:+.2f}st")))
        now = 0
        for tick, _o, msg in sorted(events, key=lambda e: (e[0], e[1])):
            msg.time = tick - now
            now = tick
            tr.append(msg)
        mf.tracks.append(tr)
    mf.save(str(path))


def run_harmony_check(
    song_dir: Path,
    out_dir: Path,
    *,
    key_text: str | None = None,
    song_path: Path | None = None,
    bpm: float | None = None,
    fix: bool = False,
    lead_path: Path | None = None,
    follow_backing_chords: bool = False,
) -> HarmonyCheckResult:
    out_dir.mkdir(parents=True, exist_ok=True)
    lead, inst, sr, song_name = load_song_audio_pair(song_dir)
    n = lead.size
    alt_lead: np.ndarray | None = None
    if lead_path is not None:
        # e.g. the Melodyne-corrected lead exported from Studio One (from the song start)
        from mix_automation.io.audio_loader import load_audio

        alt, _ = load_audio(lead_path, target_sr=sr, mono=False)
        alt = np.mean(np.atleast_2d(alt), axis=0)
        alt_lead = np.pad(alt, (0, max(0, n - alt.size)))[:n].astype(np.float32)
    lanes = discover_harmony_lanes(song_dir, sr, n, lead)
    if not lanes:
        raise SystemExit(f"no harmony stems found in {song_dir}")
    inst_m = inst.mean(axis=0)
    det_key, det_r, tuning = detect_key(inst_m, sr)
    key = Key.parse(key_text) if key_text else det_key
    key_source = "指定" if key_text else f"オケから推定（相関 {det_r:.2f}）"
    if song_path is not None:
        spb, per_bar = _song_tempo(song_path)
    else:
        spb, per_bar = 60.0 / float(bpm or 120.0), 4

    import librosa

    hop_c = round(sr * K2.ENV_HOP_S * 2.0)
    chroma = librosa.feature.chroma_cqt(y=inst_m.astype(np.float32), sr=sr, tuning=tuning, hop_length=hop_c)
    chroma_t = np.arange(chroma.shape[1]) * hop_c / sr

    def chroma_at(t0: float, t1: float) -> np.ndarray:
        # at least one beat around the note, so the chord, not a passing bass note, decides
        mid, half = 0.5 * (t0 + t1), max(0.5 * (t1 - t0), 0.5 * spb)
        sel = (chroma_t >= mid - half) & (chroma_t <= mid + half)
        return chroma[:, sel].mean(axis=1) if np.any(sel) else np.zeros(chroma.shape[0])

    lead_t, lead_m = pitch_track_midi(lead, sr, tuning)
    export_share = None
    if alt_lead is not None:
        _t_alt, alt_m = pitch_track_midi(alt_lead, sr, tuning)
        lead_m, export_share = fuse_lead_pitch(lead_m, alt_m)
        lead_t = lead_t[: lead_m.size]
    onsets = np.asarray([s.onset_s for s in segment_syllables(lead.astype(np.float64), sr).syllables])
    checks: list[NoteCheck] = []
    lane_info: dict[str, dict] = {}
    for lane in lanes:
        mono = lane.audio if lane.audio.ndim == 1 else lane.audio.mean(axis=0)
        t, m = pitch_track_midi(mono, sr, tuning)
        # same signal length and analysis settings -> same Praat frame grid; map by nearest frame time
        idx = np.clip(np.searchsorted(lead_t, t), 0, lead_t.size - 1)
        lm = lead_m[idx]
        steps_named = lane_scale_steps(lane.name, lane.role)
        lc, steps = check_lane(
            lane.name, steps_named, t, m, lm, key, onsets, chroma_at=chroma_at if follow_backing_chords else None
        )
        checks += lc
        counts = {v: sum(c.verdict == v for c in lc) for v in VERDICT_JA}
        lane_info[lane.name] = {
            "file": lane.source.name,
            "role": lane.role,
            "scale_steps": steps,
            "steps_from": "名前" if steps_named is not None else "推定",
            "notes": len(lc),
            **counts,
        }

    # notes.csv + report.md
    with (out_dir / "notes.csv").open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["lane", "start_s", "end_s", "bar:beat", "syllable", "lead", "lead_dev_c", "harm", "target", "correction_st", "verdict", "borrowed"])
        for c in checks:
            w.writerow([c.lane, f"{c.start_s:.3f}", f"{c.end_s:.3f}", _bar_beat(c.start_s, spb, per_bar), c.syllable,
                        note_name(c.lead_midi) if np.isfinite(c.lead_midi) else "", f"{c.lead_dev_cents:.0f}" if np.isfinite(c.lead_dev_cents) else "",
                        f"{note_name(c.harm_midi)} ({(c.harm_midi - round(c.harm_midi)) * 100:+.0f}c)", note_name(c.target), f"{c.correction_st:+.2f}", c.verdict, " ".join(c.borrowed)])
    lead_src = (
        f"{lead_path.name}（音高が取れた {export_share * 100:.0f}% のフレーム。残りは録音そのままのリードで補完）"
        if lead_path is not None and export_share is not None
        else "録音そのまま（未修正）のリード"
    )
    md = [f"# ハモ音程チェック — {song_name}", "", f"- 基準のリード: {lead_src}", f"- 調: **{key.name}**（{key_source}）、スケール: {' '.join(note_name(p + 60)[:-1] for p in key.pcs)}",
          f"- オケのチューニング: {tuning * 100:+.0f} セント（A440 基準）",
          "- 判定: スケール外 = 歌った音がスケールにない / 音程違い = スケール内だが名前の音程（+5 なら5度）と違う / ピッチずれ = 音は合っているが ±20 セント超",
          "- リードの音は、そのときの実際の音高をスケールの最寄りの音に合わせて決めています（リード自体のずれは「リード」列のセント）。", ""]
    scale_note = "（オケのコードに合わせてスケールを局所的に置き換え）" if follow_backing_chords else "（厳密: 指定スケールのみ）"
    md.insert(len(md) - 1, f"- スケールの扱い: {scale_note}")
    md += ["| レーン | 想定 | 音符 | スケール外 | 音程違い | ピッチずれ | リード不明確 | OK |", "|---|---|---|---|---|---|---|---|"]
    for name, li in lane_info.items():
        md.append(f"| {name} | {li['scale_steps']:+d} 音階（{li['steps_from']}） | {li['notes']} | {li['off_scale']} | {li['wrong_interval']} | {li['out_of_tune']} | {li['lead_unclear']} | {li['ok'] + li['no_lead']} |")
    head = ["| 時刻 | 小節:拍 | 音節 | レーン | リード | ハモ（実際） | 正しい音 | 補正 | 判定 | 借用 |", "|---|---|---|---|---|---|---|---|---|---|"]
    md += ["", "## 要修正の音（時刻順、`--fix` はこれだけを直す）", "", *head]
    for c in sorted((c for c in checks if c.verdict in FLAGGED), key=lambda c: c.start_s):
        lead_s = f"{note_name(c.lead_note)}（{c.lead_dev_cents:+.0f}c）" if c.lead_note >= 0 else "—"
        md.append(f"| {_mmss(c.start_s)} | {_bar_beat(c.start_s, spb, per_bar)} | {c.syllable} | {c.lane} | {lead_s} | "
                  f"{note_name(c.harm_midi)}（{(c.harm_midi - round(c.harm_midi)) * 100:+.0f}c） | {note_name(c.target)} | {c.correction_st:+.2f} 半音 | {VERDICT_JA[c.verdict]} | {' '.join(c.borrowed)} |")
    md += ["", "## リード不明確（自動修正しない）", "",
           "その瞬間のリード自体がスケール外の音に近く、正しいハモの音が決まらない箇所。リードを直すか、耳で判断してください。", "", *head]
    for c in sorted((c for c in checks if c.verdict == "lead_unclear"), key=lambda c: c.start_s):
        md.append(f"| {_mmss(c.start_s)} | {_bar_beat(c.start_s, spb, per_bar)} | {c.syllable} | {c.lane} | {note_name(c.lead_midi)}（実音） | "
                  f"{note_name(c.harm_midi)}（{(c.harm_midi - round(c.harm_midi)) * 100:+.0f}c） | — | — | {VERDICT_JA[c.verdict]} | |")
    report_md = out_dir / "report.md"
    report_md.write_text("\n".join(md) + "\n", encoding="utf-8")
    (out_dir / "summary.json").write_text(
        json.dumps({"key": key.name, "key_source": key_source, "tuning_st": tuning, "lead_export_share": export_share, "lanes": lane_info}, ensure_ascii=False, indent=1),
        encoding="utf-8",
    )
    write_midi_guide(out_dir / "harmony_guide.mid", checks, spb, list(lane_info))
    marker_song = write_marker_song(song_path, checks, spb) if song_path is not None else None

    fixed_dir: Path | None = None
    if fix:
        fixed_dir = out_dir / "input_fixed" / song_dir.name
        if fixed_dir.exists():
            raise SystemExit(f"{fixed_dir} exists; refusing to overwrite")
        fixed_dir.mkdir(parents=True)
        lane_files = {ln.source.name for ln in lanes}
        for f in song_dir.iterdir():
            if f.is_file() and f.name not in lane_files:
                shutil.copy2(f, fixed_dir / f.name)
        fix_log = {}
        for lane in lanes:
            data, lane_sr = sf.read(lane.source, dtype="float32", always_2d=True)
            if lane_sr != sr:
                raise SystemExit(f"{lane.source.name}: {lane_sr} Hz differs from the session rate {sr} Hz")
            lc = [c for c in checks if c.lane == lane.name]
            chans = []
            fixed_n = 0
            for ch in range(data.shape[1]):
                y, fixed_n = correct_lane(data[:, ch], sr, lc)
                chans.append(y)
            sf.write(fixed_dir / lane.source.name, np.stack(chans, axis=1), sr, subtype="PCM_24")
            fix_log[lane.name] = fixed_n
        (out_dir / "fix_log.json").write_text(json.dumps(fix_log, ensure_ascii=False, indent=1), encoding="utf-8")
    return HarmonyCheckResult(key, key_source, lane_info, checks, report_md, marker_song, fixed_dir)
