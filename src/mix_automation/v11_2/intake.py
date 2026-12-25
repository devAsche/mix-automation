"""Smart song intake (v11.3 switch ``smart_intake``): which files of a song folder are really used.

Three failures of the plain loader, all seen in the local songs:

1. the off-vocal has no "inst" / "off vocal" in its name: it is found by its sound (true stereo, plays through
   most of the song) - or the song stops with a list of the candidates;
2. one recording is exported twice (mono and stereo version of a harmony): one copy is kept;
3. an old and a new take of the lead lie side by side: one coherent take is kept instead of mixing both.

Every decision is written to ``intake_report``. Files are only read, never moved or changed.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.harmony import STEM_NAME_SEPARATOR, HarmonyLane, load_harmony_lanes

AUDIO_SUFFIXES = frozenset({".wav", ".flac", ".mp3", ".m4a", ".ogg", ".aif", ".aiff", ".webm"})
# Our own / the user's finished mixes and listening copies: never an input
MIXDOWN_TOKENS = ("mixdown", "automix", "自mix", "_master", "_vocalbus", "_listen", "オケなし")
# Released versions of the song (they contain the original singer)
ORIGINAL_SONG_TOKENS = ("feat", "ft.", "mp3temp", "original", "cover", "本家", "原曲")
REVISION_MARKER = re.compile(r"修正|リテイク|録り直し|(?<![a-z])(?:retake|new|fix|fixed|rev)(?![a-z])")


@dataclass(frozen=True)
class IntakeBundle:
    lead_mono: np.ndarray  # (N,)
    inst_stereo: np.ndarray  # (2, N)
    sr: int
    song_name: str
    harmony_lanes: list[HarmonyLane]
    intake_report: dict[str, Any]


@dataclass(frozen=True, eq=False)
class StemProbe:
    """Low-rate view of one vocal file, enough to compare it with the others."""

    path: Path
    role: str | None
    mono: np.ndarray
    env: np.ndarray
    sung: np.ndarray
    peak: float
    genuine_stereo: bool
    mtime: float

    @property
    def silent(self) -> bool:
        return self.peak < 10.0 ** (K.INTAKE_SILENT_PEAK_DB / 20.0)


@dataclass
class _Decisions:
    dropped_duplicates: list[dict[str, Any]] = field(default_factory=list)
    dropped_alt_takes: list[dict[str, Any]] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)


def _norm(name: str) -> str:
    return unicodedata.normalize("NFKC", name).lower()


def _side_mid_db(st: np.ndarray) -> float:
    a = np.atleast_2d(np.asarray(st, dtype=np.float64))
    if a.shape[0] < 2:
        return float("-inf")
    side = float(np.mean((a[0] - a[1]) ** 2))
    mid = float(np.mean((a[0] + a[1]) ** 2))
    return 10.0 * float(np.log10(max(side, K.EPS_POWER) / max(mid, K.EPS_POWER)))


def _envelope(mono: np.ndarray, sr: int) -> np.ndarray:
    w = max(1, round(K.INTAKE_FRAME_S * sr))
    n = mono.size // w * w
    return np.sqrt(np.mean(mono[:n].astype(np.float64).reshape(-1, w) ** 2, axis=1))


def probe_stem(path: Path, role: str | None) -> StemProbe:
    from mix_automation.io.audio_loader import load_audio

    st, _ = load_audio(path, target_sr=int(K.INTAKE_RATE_HZ), mono=False)
    mono = np.mean(st, axis=0, dtype=np.float32)
    env = _envelope(mono, int(K.INTAKE_RATE_HZ))
    top = float(np.max(env)) if env.size else 0.0
    return StemProbe(
        path=path,
        role=role,
        mono=mono,
        env=env,
        sung=env > max(top * 10.0 ** (-K.INTAKE_SUNG_DROP_DB / 20.0), 10.0 ** (K.INTAKE_SILENT_PEAK_DB / 20.0)),
        peak=float(np.max(np.abs(mono))) if mono.size else 0.0,
        genuine_stereo=_side_mid_db(st) > K.STEREO_MIN_SIDE_DB,
        mtime=path.stat().st_mtime,
    )


# ---------------------------------------------------------------------------------------------
# 1. Same recording exported twice
# ---------------------------------------------------------------------------------------------
def waveform_match(a: np.ndarray, b: np.ndarray, rate: int) -> float:
    """|Normalised cross-correlation| at the best lag within SAME_RECORDING_MAX_LAG_S (polarity-agnostic)."""
    n = min(a.size, b.size)
    lag = max(1, round(K.SAME_RECORDING_MAX_LAG_S * rate))
    if n <= lag:
        return 0.0
    x, y = a[:n].astype(np.float64), b[:n].astype(np.float64)
    norm = float(np.linalg.norm(x) * np.linalg.norm(y))
    if norm <= 0.0:
        return 0.0
    size = 2 ** int(np.ceil(np.log2(2 * n)))
    c = np.fft.irfft(np.fft.rfft(x, size) * np.conj(np.fft.rfft(y, size)), size)
    return float(np.max(np.abs(np.concatenate([c[: lag + 1], c[-lag:]])))) / norm


def _envelope_match(a: np.ndarray, b: np.ndarray) -> float:
    """Best cosine similarity of two level envelopes shifted by at most one frame."""
    n = min(a.size, b.size)
    if n < 2:
        return 0.0
    x, y = a[:n], b[:n]
    pairs = ((x, y), (x[1:], y[:-1]), (x[:-1], y[1:]))
    return max(float(np.dot(p, q) / max(float(np.linalg.norm(p) * np.linalg.norm(q)), K.EPS_POWER)) for p, q in pairs)


def same_recording(a: StemProbe, b: StemProbe) -> float:
    """Waveform correlation of two stems (0.0 when their level envelopes already rule a copy out)."""
    if _envelope_match(a.env, b.env) < K.SAME_RECORDING_ENVELOPE_MIN:
        return 0.0
    return waveform_match(a.mono, b.mono, int(K.INTAKE_RATE_HZ))


def _keep_order(p: StemProbe) -> tuple[bool, bool, bool, int, str]:
    """Sort key: the copy that sorts first is kept (a lead before a harmony, genuine stereo before mono,
    ``stems/`` before the song folder, then the shorter name)."""
    return (p.role != "main", not p.genuine_stereo, p.path.parent.name != "stems", len(p.path.name), str(p.path))


def drop_duplicate_recordings(probes: list[StemProbe], out: _Decisions) -> list[StemProbe]:
    kept: list[StemProbe] = []
    for p in sorted(probes, key=_keep_order):
        twin, corr = next(((k, c) for k in kept if (c := same_recording(p, k)) > K.SAME_RECORDING_CORR), (None, 0.0))
        if twin is None:
            kept.append(p)
            continue
        out.dropped_duplicates.append(
            {"file": p.path.name, "kept": twin.path.name, "waveform_corr": round(corr, K.REPORT_DECIMALS)}
        )
    return [p for p in probes if p in kept]


# ---------------------------------------------------------------------------------------------
# 2. Old and new takes of the lead
# ---------------------------------------------------------------------------------------------
def overlap_ratio(a: np.ndarray, b: np.ndarray) -> float:
    """Share of the shorter part's sung frames in which the other one sings too."""
    n = min(a.size, b.size)
    shorter = int(min(np.count_nonzero(a[:n]), np.count_nonzero(b[:n])))
    return float(np.count_nonzero(a[:n] & b[:n])) / shorter if shorter else 0.0


def take_group(path: Path) -> tuple[str, str]:
    """Files of one take share this key: the text before the last ' - ' and the part name with its number
    blanked ('main 1' / 'main 2' -> 'main #', but 'main1' -> 'main#')."""
    prefix, _sep, part = path.stem.rpartition(STEM_NAME_SEPARATOR)
    return prefix, re.sub(r"\d+", "#", _norm(part))


def _energy(probes: list[StemProbe]) -> float:
    return float(sum(np.sum(p.env[p.sung] ** 2) for p in probes))


def _is_revised(probes: list[StemProbe]) -> bool:
    return all(REVISION_MARKER.search(_norm(p.path.stem)) for p in probes)


def _choose_take(a: list[StemProbe], b: list[StemProbe]) -> tuple[bool, str]:
    """(True when take ``a`` is the one to keep, evidence)."""
    if _is_revised(a) != _is_revised(b):
        return _is_revised(a), "revision_marker"
    if min(p.mtime for p in a) - max(p.mtime for p in b) > K.TAKE_MTIME_MARGIN_S:
        return True, "newer_files"
    if min(p.mtime for p in b) - max(p.mtime for p in a) > K.TAKE_MTIME_MARGIN_S:
        return False, "newer_files"
    return _energy(a) >= _energy(b), "louder_take"


def select_lead_take(leads: list[StemProbe], out: _Decisions) -> list[StemProbe]:
    """Drop lead files that repeat a part another lead file already sings. Parts sung only once stay, whichever
    take they belong to (a retake of one phrase does not throw the rest of the old take away)."""

    def clash(x: StemProbe, y: StemProbe) -> bool:
        return overlap_ratio(x.sung, y.sung) > K.LEAD_OVERLAP_MAX_RATIO

    groups: dict[tuple[str, str], list[StemProbe]] = {}
    for p in leads:
        groups.setdefault(take_group(p.path), []).append(p)
    dropped: dict[Path, str] = {}

    def drop(losers: list[StemProbe], evidence: str) -> None:
        dropped.update({p.path: evidence for p in losers})

    keys = list(groups)
    for i, ka in enumerate(keys):
        for kb in keys[i + 1 :]:
            ga = [p for p in groups[ka] if p.path not in dropped]
            gb = [p for p in groups[kb] if p.path not in dropped]
            ca = [p for p in ga if any(clash(p, q) for q in gb)]
            cb = [q for q in gb if any(clash(p, q) for p in ga)]
            if ca and cb:
                keep_a, evidence = _choose_take(ca, cb)
                drop(cb if keep_a else ca, evidence)
    # Numbered files of one group that still sing together: nothing tells them apart but their level
    for g in groups.values():
        kept: list[StemProbe] = []
        for p in sorted(g, key=lambda q: (-_energy([q]), str(q.path))):
            if p.path in dropped:
                continue
            if any(clash(p, q) for q in kept):
                drop([p], "louder_take")
            else:
                kept.append(p)

    active = [p for p in leads if p.path not in dropped]
    for p in leads:
        if p.path not in dropped:
            continue
        alone = p.sung.copy()
        for q in active:
            m = min(alone.size, q.sung.size)
            alone[:m] &= ~q.sung[:m]
        lost_s = float(np.count_nonzero(alone)) * K.INTAKE_FRAME_S
        rivals = [q.path.name for q in active if clash(p, q)]
        evidence = dropped[p.path]
        out.dropped_alt_takes.append(
            {"file": p.path.name, "kept": rivals, "decided_by": evidence, "sung_only_here_s": round(lost_s, 2)}
        )
        if evidence == "louder_take":
            out.warnings.append(
                f"'{p.path.name}' sings together with {rivals}; neither the names nor the file dates tell which take is "
                "newer, so the louder one is the lead. Put 'double' in its name to use it as a double."
            )
        if lost_s >= K.TAKE_UNCOVERED_WARN_S:
            out.warnings.append(f"'{p.path.name}' was dropped but sings {lost_s:.1f} s where no kept lead sings.")
    return active


# ---------------------------------------------------------------------------------------------
# 3. Off-vocal without a telling name
# ---------------------------------------------------------------------------------------------
def _duration_s(path: Path) -> float:
    if path.suffix.lower() in {".wav", ".flac", ".ogg"}:
        return float(sf.info(str(path)).duration)
    return probe_stem(path, None).mono.size / K.INTAKE_RATE_HZ


def find_inst_by_sound(song_dir: Path) -> tuple[Path, list[dict[str, Any]]]:
    """The one stereo file that plays through most of the song. Raises with the list of candidates otherwise."""
    from mix_automation.io.audio_loader import _classify_filename_role

    files = [
        p
        for p in sorted(song_dir.iterdir())
        if p.is_file() and p.suffix.lower() in AUDIO_SUFFIXES and not any(t in _norm(p.name) for t in MIXDOWN_TOKENS)
    ]
    vocal = [p for p in files if _classify_filename_role(p.stem) is not None]
    others = [p for p in files if p not in vocal]
    vocal += sorted((song_dir / "stems").glob("*.wav"))
    probes = {p: probe_stem(p, None) for p in others}
    duration = {p: _duration_s(p) for p in (*others, *vocal)}
    longest = max(duration.values(), default=0.0)
    rows: list[dict[str, Any]] = []
    good: list[Path] = []
    for p, q in probes.items():
        active = float(np.count_nonzero(q.sung)) / max(q.sung.size, 1)
        released = any(t in _norm(p.name) for t in ORIGINAL_SONG_TOKENS)
        long_enough = duration[p] >= K.INST_MIN_DURATION_RATIO * longest
        rows.append(
            {
                "file": p.name,
                "stereo": q.genuine_stereo,
                "active_ratio": round(active, 2),
                "duration_s": round(duration[p], 1),
                "looks_like_released_song": released,
            }
        )
        if q.genuine_stereo and long_enough and active >= K.INST_MIN_ACTIVE_RATIO and not released:
            good.append(p)
    if len(good) == 1:
        return good[0], rows
    listing = "\n".join(
        f"  - {r['file']} ({'stereo' if r['stereo'] else 'mono'}, {r['duration_s']} s, plays {r['active_ratio']:.0%}"
        f"{', looks like the released song' if r['looks_like_released_song'] else ''})"
        for r in rows
    )
    found = "more than one file could be" if good else "no file sounds like"
    raise FileNotFoundError(
        f"No off-vocal found in {song_dir}: {found} the backing track. Put 'inst' or 'off vocal' in the name of the "
        f"right file. Candidates:\n{listing or '  (no audio files besides the vocal stems)'}"
    )


# ---------------------------------------------------------------------------------------------
# Whole intake
# ---------------------------------------------------------------------------------------------
def _discover(song_dir: Path, out: _Decisions) -> tuple[dict[str, Any], dict[str, Any]]:
    from mix_automation.pipeline import discover_song_assets

    try:
        return dict(discover_song_assets(song_dir)), {"inst_found_by": "name"}
    except FileNotFoundError as e:
        if "INST" not in str(e):  # the vocal stems are missing, not the off-vocal
            raise
        inst, rows = find_inst_by_sound(song_dir)
        found = dict(discover_song_assets(song_dir, inst_file=inst))
    out.warnings.append(f"No file name says off-vocal; '{inst.name}' was chosen by its sound.")
    return found, {"inst_found_by": "sound", "inst_candidates": rows}


def _split_roles(probes: list[StemProbe], out: _Decisions) -> tuple[list[StemProbe], list[StemProbe]]:
    """(lead files, all other vocal files). Without any lead name the strongest double becomes the lead."""
    leads = [p for p in probes if p.role == "main"]
    if leads:
        return leads, [p for p in probes if p.role != "main"]
    doubles = [p for p in probes if p.role == "double"]
    if not doubles:
        raise FileNotFoundError(
            "No lead vocal found: put 'main' or 'メイン' in the name of the lead. Vocal files: "
            + ", ".join(p.path.name for p in probes)
        )
    lead = max(doubles, key=lambda p: _energy([p]))
    out.warnings.append(f"No file is named as the lead; the strongest double '{lead.path.name}' is used as the lead.")
    return [lead], [p for p in probes if p is not lead]


def _load_lead(paths: list[Path], sr: int) -> np.ndarray:
    from mix_automation.io.audio_loader import (
        consolidate_vocal_stem_folder,
        set_stem_role_overrides,
    )
    from mix_automation.v11.analyzer import _to_mono

    prev = set_stem_role_overrides({p.stem: "main" for p in paths})
    try:
        return _to_mono(consolidate_vocal_stem_folder(paths, target_sr=sr).lead_mono).astype(np.float32)
    finally:
        set_stem_role_overrides(prev)


def resolve_song_intake(
    song_dir: Path,
    target_sr: int = K.SONG_RATE_HZ,
    *,
    smart: bool = True,
    with_harmony: bool = True,
) -> IntakeBundle:
    """Lead, off-vocal and harmony lanes of a song folder, plus the record of every choice made.

    ``smart=False`` is the unchanged v11.2 loader. ``with_harmony=False`` skips loading the harmony lanes.
    """
    song_dir = Path(song_dir)
    if not smart:
        return _legacy_intake(song_dir, target_sr, with_harmony=with_harmony)

    from mix_automation.io.audio_loader import _classify_filename_role, load_audio
    from mix_automation.v11.analyzer import _to_stereo_2xn

    out = _Decisions()
    found, how = _discover(song_dir, out)
    for p in found.get("stems_superseded") or []:
        out.dropped_alt_takes.append({"file": p.name, "kept": [], "decided_by": "revision_marker"})
    probes = [probe_stem(p, _classify_filename_role(p.stem)) for p in found["stems"]]
    silent = [p for p in probes if p.silent]
    sounding = [p for p in probes if not p.silent]
    if not sounding:
        raise FileNotFoundError(f"All vocal stems in {song_dir} are silent: {[p.path.name for p in silent]}")
    leads, others = _split_roles(drop_duplicate_recordings(sounding, out), out)
    leads = select_lead_take(leads, out)

    inst_audio, sr = load_audio(found["inst"], target_sr=target_sr, mono=False)
    inst = _to_stereo_2xn(inst_audio)
    lead = _load_lead([p.path for p in leads], int(sr))
    # As the plain loader: the song lasts as long as the longest vocal file, cut to the off-vocal
    vocal_n = max(round(p.mono.size * sr / K.INTAKE_RATE_HZ) for p in probes)
    if vocal_n - lead.size > sr * K.INTAKE_FRAME_S:
        lead = np.pad(lead, (0, vocal_n - lead.size))
    n = min(lead.size, inst.shape[1])
    lead = lead[:n]
    lanes = load_harmony_lanes([p.path for p in others], int(sr), n, lead) if with_harmony else []
    report: dict[str, Any] = {
        "smart": True,
        "inst_path": str(found["inst"]),
        **how,
        "lead_files": [p.path.name for p in leads],
        "harmony_files": [p.path.name for p in others],
        "dropped_duplicates": out.dropped_duplicates,
        "dropped_alt_takes": out.dropped_alt_takes,
        "dropped_silent": [p.path.name for p in silent],
        "warnings": out.warnings,
    }
    return IntakeBundle(lead, inst[:, :n].astype(np.float32), int(sr), song_dir.name, lanes, report)


def _legacy_intake(song_dir: Path, target_sr: int, *, with_harmony: bool) -> IntakeBundle:
    from mix_automation.pipeline import discover_song_assets
    from mix_automation.v11.engine import load_song_audio_pair
    from mix_automation.v11_2.harmony import discover_harmony_lanes

    lead, inst, sr, name = load_song_audio_pair(song_dir, target_sr)
    lanes = discover_harmony_lanes(song_dir, sr, lead.size, lead) if with_harmony else []
    found = discover_song_assets(song_dir)
    report = {
        "smart": False,
        "inst_path": str(found["inst"]),
        "lead_files": [],
        "harmony_files": [lane.source.name for lane in lanes],
        "stem_files": [Path(p).name for p in found["stems"]],
        "dropped_duplicates": [],
        "dropped_alt_takes": [],
        "warnings": [],
    }
    return IntakeBundle(lead, inst, sr, name, lanes, report)
