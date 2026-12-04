"""v8 R5b 1': section map for the lead (docs/v8r_sections/spec_1prime.md 1 章).

The map only feeds the r5b chain (chain.lead_tone / section_post / build_sends with `smap`); without a
map the chain is the R5 chain, unchanged.

- Sections: dsp.vst3_optimizer.detect_song_sections (the v7 call). Chorus -> chorus, Verse_PreChorus ->
  verse (A and B melo are not told apart), Quiet_Bridge_Verse -> quiet, Instrumental -> none.
- Boundary snapping: structure boundaries were 1-2 s off from where Ryo hears them (SFU chorus 0:53 ->
  detected 0:54.3, Eva 1:31 -> 1:29.7, Eva first phrase 0:20 -> 0:22.3; spec 1 章). Each boundary moves to
  the point of the nearest lead pause (P.56 inactive >= SNAP_MIN_PAUSE_S, within SNAP_RANGE_S) closest to
  it, between the pause start and SNAP_BEFORE_ONSET_S before the pause end (the next phrase onset), and
  never more than SNAP_RANGE_S away (coordinator decision 2026-11-28: on Eva "snap to the pause end" moved
  boundaries by up to 14.5 s across long pauses); no pause in range -> not moved.
- level_db = P.56 active level of the lead in the section; sections with < MIN_ACTIVE_S active or
  type none are not measured (trim 0). L_ref = active-time weighted mean of the measured levels.
  trim_db = clip(L_ref - level_db, +-TRIM_MAX_DB) (before the compressors), restore_db =
  clip(-trim_db, +-RESTORE_MAX_DB) (after them: gives back up to 1.5 dB of the section difference).
- head_env: per chorus, 1 for HEAD_HOLD_S from the first lead onset, raised-cosine rise HEAD_RISE_S
  (ending at the onset) and fall HEAD_FALL_S, kept inside the first half of the section
  (rulebook 5.2 ZKot7JyrTZA@10:37: the first few words of the chorus a little louder).
- Per-sample curves are joined by raised-cosine ramps of 1 beat (60 / tempo_bpm s) centred on the
  boundaries.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np

from mix_automation.v8 import dsp
from mix_automation.v8.metrics._core import HOP, N_FFT, p56_activity

TYPES = ("verse", "chorus", "quiet")
TYPE_INDEX = {"verse": 0, "chorus": 1, "quiet": 2}
_ROLE_TYPE = {"Chorus": "chorus", "Verse_PreChorus": "verse", "Quiet_Bridge_Verse": "quiet", "Instrumental": None}

# All values: spec_1prime.md 1 章.
SNAP_RANGE_S = 3.0          # boundaries were 1.3-2.3 s off (three cases above)
SNAP_MIN_PAUSE_S = 0.25     # a lead pause = P.56 inactive for >= 0.25 s
SNAP_BEFORE_ONSET_S = 0.1   # boundary 0.1 s before the next phrase onset
# A snap may not leave a section shorter than detect_song_sections' own minimum span (5.5 s,
# dsp/vst3_optimizer.py): on Eva a long pause pulled 148.8 s to 160.6 s and left a 1.3 s "chorus".
SNAP_MIN_SECTION_S = 5.5
MIN_ACTIVE_S = 2.0
TRIM_MAX_DB = 6.0
RESTORE_MAX_DB = 1.5
HEAD_HOLD_S = 1.5
HEAD_RISE_S = 0.03
HEAD_FALL_S = 0.3
RAMP_BEATS = 1.0
# first sample of the centre hop of stft frame 0 (frame f covers [f*HOP, f*HOP + N_FFT))
_FRAME_OFFSET = (N_FFT - HOP) // 2


def section_type(label: str) -> str | None:
    """'03_Chorus' -> 'chorus', '02_Verse_PreChorus' -> 'verse', '05_Quiet_Bridge_Verse' -> 'quiet',
    '01_Instrumental' (or unknown) -> None."""
    head, _, role = label.partition("_")
    return _ROLE_TYPE.get(role if head.isdigit() else label)


def sample_mask(frame_mask: np.ndarray, n: int) -> np.ndarray:
    """Frame activity -> per-sample mask (each sample takes the frame whose centre hop contains it)."""
    fm = np.asarray(frame_mask, dtype=bool)
    if fm.size == 0:
        return np.zeros(n, dtype=bool)
    m = np.concatenate([np.full(_FRAME_OFFSET, fm[0]), np.repeat(fm, HOP)])
    if len(m) < n:
        m = np.concatenate([m, np.full(n - len(m), fm[-1])])
    return m[:n]


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    m = np.concatenate([[False], np.asarray(mask, bool), [False]])
    d = np.diff(m.astype(int))
    return list(zip(np.flatnonzero(d == 1), np.flatnonzero(d == -1), strict=True))


def lead_pauses(frame_mask: np.ndarray, sr: int, min_s: float = SNAP_MIN_PAUSE_S) -> list[tuple[float, float]]:
    """(start_s, end_s) of the lead's P.56-inactive runs of at least min_s."""
    out = []
    for s, e in _runs(~np.asarray(frame_mask, bool)):
        a, b = (s * HOP + _FRAME_OFFSET) / sr, (e * HOP + _FRAME_OFFSET) / sr
        if b - a >= min_s:
            out.append((a, b))
    return out


def snap_boundaries(bounds: Sequence[float], pauses: Sequence[tuple[float, float]], ramp_s: float,
                    rng_s: float = SNAP_RANGE_S, before_s: float = SNAP_BEFORE_ONSET_S,
                    min_section_s: float = SNAP_MIN_SECTION_S) -> list[float]:
    """Each boundary -> the point of the nearest pause (within rng_s) closest to it, clipped to
    [pause start, pause end - before_s] and to +-rng_s; unchanged when there is no such pause or when the
    move would leave a section shorter than max(ramp_s, min_section_s)."""
    out: list[float] = []
    for j, b in enumerate(bounds):
        best = None
        for a, e in pauses:
            d = 0.0 if a <= b <= e else min(abs(b - a), abs(b - e))
            if d <= rng_s and (best is None or d < best[0]):
                best = (d, a, max(a, e - before_s))
        nb = b if best is None else float(np.clip(np.clip(b, best[1], best[2]), b - rng_s, b + rng_s))
        prev = out[-1] if out else -math.inf
        nxt = bounds[j + 1] if j + 1 < len(bounds) else math.inf
        gap = max(ramp_s, min_section_s)
        if not (prev + gap < nb < nxt - gap):
            nb = b
        out.append(float(nb))
    return out


def ramped_steps(values: Sequence[float], bounds_s: Sequence[float], n: int, sr: int, ramp_s: float) -> np.ndarray:
    """Piecewise-constant curve (values[k] on section k, bounds_s[k] between k and k+1), each step joined
    by a raised-cosine ramp of ramp_s seconds centred on the boundary."""
    vals = [float(v) for v in values]
    out = np.full(n, vals[0] if vals else 0.0, dtype=np.float64)
    for j, b in enumerate(bounds_s):
        d = vals[j + 1] - vals[j]
        if d == 0.0:
            continue
        i0 = min(n, max(0, math.ceil((b - ramp_s / 2) * sr)))
        i1 = min(n, max(0, math.ceil((b + ramp_s / 2) * sr)))
        out[i1:] += d
        if i1 > i0:
            t = np.arange(i0, i1) / sr
            out[i0:i1] += d * (0.5 - 0.5 * np.cos(np.pi * (t - (b - ramp_s / 2)) / ramp_s))
    return out


def trims(levels: Sequence[float | None], active_s: Sequence[float]) -> tuple[list[float], list[float], float | None]:
    """(trim_db, restore_db, L_ref) per section; None level = not measured (trim 0)."""
    idx = [i for i, lv in enumerate(levels) if lv is not None and active_s[i] > 0]
    if not idx:
        return [0.0] * len(levels), [0.0] * len(levels), None
    w = np.array([active_s[i] for i in idx], float)
    lref = float(np.sum(w * np.array([levels[i] for i in idx], float)) / np.sum(w))
    trim = [0.0] * len(levels)
    for i in idx:
        trim[i] = float(np.clip(lref - float(levels[i]), -TRIM_MAX_DB, TRIM_MAX_DB))
    restore = [float(np.clip(-t, -RESTORE_MAX_DB, RESTORE_MAX_DB)) for t in trim]
    return trim, restore, lref


def head_envelope(n: int, sr: int, chorus_spans: Sequence[tuple[float, float]], act: np.ndarray) -> tuple[np.ndarray, list]:
    """head_env (0..1) and the onset time per chorus (None when no head fits in its first half)."""
    env = np.zeros(n, dtype=np.float64)
    onsets: list[float | None] = []
    for t0, t1 in chorus_spans:
        s0, s1 = max(0, int(t0 * sr)), min(n, int(t1 * sr))
        on = np.flatnonzero(act[s0:s1])
        if on.size == 0:
            onsets.append(None)
            continue
        t_on = (s0 + int(on[0])) / sr
        hold_end = min(t_on + HEAD_HOLD_S, 0.5 * (t0 + t1) - HEAD_FALL_S)
        if hold_end <= t_on:
            onsets.append(None)
            continue
        onsets.append(round(t_on, 3))
        pts = np.array([t_on - HEAD_RISE_S, t_on, hold_end, hold_end + HEAD_FALL_S])
        i = np.clip(np.ceil(pts * sr).astype(int), 0, n)
        t = np.arange(i[0], i[1]) / sr
        win = np.zeros(n)
        win[i[0]:i[1]] = 0.5 - 0.5 * np.cos(np.pi * (t - pts[0]) / HEAD_RISE_S)
        win[i[1]:i[2]] = 1.0
        t = np.arange(i[2], i[3]) / sr
        win[i[2]:i[3]] = 0.5 + 0.5 * np.cos(np.pi * (t - pts[2]) / HEAD_FALL_S)
        env = np.maximum(env, win)
    return env, onsets


@dataclass
class SectionMap:
    sections: list[dict]   # {label, type, t0, t1, active_s, level_db, trim_db, restore_db}
    type_idx: np.ndarray   # int8 per sample: 0 verse, 1 chorus, 2 quiet, -1 none
    chorus_env: np.ndarray  # float32 0..1, ramped
    trim_db: np.ndarray    # float32 per sample, ramped
    restore_db: np.ndarray  # float32 per sample, ramped
    head_env: np.ndarray   # float32 0..1
    quiet_env: np.ndarray  # float32 0..1, ramped (fader_quiet_db; spec 3 章 "type ごとの env")
    info: dict[str, Any] = field(default_factory=dict)

    @property
    def n(self) -> int:
        return len(self.type_idx)

    def cut(self, lay: Any) -> SectionMap:
        """Every per-sample array through lay.cut(arr, lay.orig_starts()) (match.Layout)."""
        st = lay.orig_starts()

        def c(a: np.ndarray) -> np.ndarray:
            return lay.cut(np.asarray(a, np.float32), st).astype(np.float32)

        ti = np.rint(lay.cut(self.type_idx.astype(np.float32), st)).astype(np.int8)
        return replace(self, type_idx=ti, chorus_env=c(self.chorus_env), trim_db=c(self.trim_db),
                       restore_db=c(self.restore_db), head_env=c(self.head_env), quiet_env=c(self.quiet_env),
                       info={**self.info, "cut": True})

    def table(self) -> list[dict]:
        return [dict(s) for s in self.sections]


def build_section_map_from_spans(lead: np.ndarray, sr: int, tempo_bpm: float,
                                 labeled: Sequence[tuple[float, float, str]]) -> SectionMap:
    """SectionMap from already detected (t0, t1, label) spans (the pure part of build_section_map)."""
    x = np.asarray(lead, dtype=np.float64)
    x = x.mean(axis=0) if x.ndim == 2 else x
    n = len(x)
    ramp_s = RAMP_BEATS * 60.0 / tempo_bpm
    fmask = dsp.active_mask(x, sr)
    act = sample_mask(fmask, n)
    spans = [(float(a), float(b)) for a, b, _ in labeled]
    types = [section_type(lbl) for _, _, lbl in labeled]
    raw_b = [0.5 * (spans[k][1] + spans[k + 1][0]) for k in range(len(spans) - 1)]
    bounds = snap_boundaries(raw_b, lead_pauses(fmask, sr), ramp_s)
    edges = [0.0, *bounds, n / sr]
    levels: list[float | None] = []
    active_s: list[float] = []
    for k in range(len(spans)):
        s0, s1 = int(edges[k] * sr), min(n, int(edges[k + 1] * sr))
        a_s = float(np.count_nonzero(act[s0:s1])) / sr
        active_s.append(round(a_s, 3))
        if types[k] is None or a_s < MIN_ACTIVE_S:
            levels.append(None)
            continue
        _, lv, _ = p56_activity(x[s0:s1].astype(np.float32), sr)
        levels.append(float(lv) if np.isfinite(lv) else None)
    trim, restore, lref = trims(levels, active_s)
    type_idx = np.full(n, -1, dtype=np.int8)
    for k, t in enumerate(types):
        s0, s1 = round(edges[k] * sr), min(n, round(edges[k + 1] * sr))
        type_idx[s0:s1] = -1 if t is None else TYPE_INDEX[t]
    chorus = ramped_steps([1.0 if t == "chorus" else 0.0 for t in types], bounds, n, sr, ramp_s)
    quiet = ramped_steps([1.0 if t == "quiet" else 0.0 for t in types], bounds, n, sr, ramp_s)
    head, onsets = head_envelope(n, sr, [(edges[k], edges[k + 1]) for k, t in enumerate(types) if t == "chorus"], act)
    secs = [{"label": lbl, "type": types[k], "t0": round(edges[k], 3), "t1": round(edges[k + 1], 3),
             "active_s": active_s[k], "level_db": None if levels[k] is None else round(levels[k], 2),
             "trim_db": round(trim[k], 2), "restore_db": round(restore[k], 2)}
            for k, (_, _, lbl) in enumerate(labeled)]
    info = {"tempo_bpm": round(tempo_bpm, 2), "ramp_s": round(ramp_s, 3), "L_ref_db": None if lref is None else round(lref, 2),
            "boundaries": [{"raw_s": round(a, 2), "snapped_s": round(b, 2)} for a, b in zip(raw_b, bounds, strict=True)],
            "detected_spans": [[a, b, lbl] for a, b, lbl in labeled], "chorus_head_onsets_s": onsets}
    f32 = np.float32
    return SectionMap(secs, type_idx, chorus.astype(f32), ramped_steps(trim, bounds, n, sr, ramp_s).astype(f32),
                      ramped_steps(restore, bounds, n, sr, ramp_s).astype(f32), head.astype(f32), quiet.astype(f32), info)


HINT_ROLE = {"chorus": "Chorus", "quiet": "Quiet_Bridge_Verse"}


def relabel_with_hints(labeled: Sequence[tuple[float, float, str]],
                       hints: Sequence[tuple[float, float, str]] | None,
                       min_share: float = 0.5) -> tuple[list[tuple[float, float, str]], list[dict]]:
    """Relabel detected spans from section hints (t0, t1, 'chorus' | 'quiet'), e.g. lead stem file names.

    Boundaries stay as detected; a span whose hinted vocal time is >= `min_share` one hint type takes that type.
    Returns the new spans and the list of changes (for the report)."""
    out: list[tuple[float, float, str]] = []
    changes: list[dict] = []
    for k, (a, b, lbl) in enumerate(labeled):
        cover: dict[str, float] = {}
        for h0, h1, kind in hints or []:
            ov = min(b, h1) - max(a, h0)
            if ov > 0 and kind in HINT_ROLE:
                cover[kind] = cover.get(kind, 0.0) + ov
        new = lbl
        if cover:
            kind, sec = max(cover.items(), key=lambda kv: kv[1])
            if sec >= min_share * sum(cover.values()) and section_type(lbl) != kind:
                new = f"{k + 1:02d}_{HINT_ROLE[kind]}"
                changes.append({"t0": round(float(a), 2), "t1": round(float(b), 2), "from": lbl, "to": new,
                                "hint_s": round(sec, 2)})
        out.append((a, b, new))
    return out, changes


def build_section_map(lead_front: np.ndarray, inst: np.ndarray, sr: int, tempo_bpm: float,
                      hints: Sequence[tuple[float, float, str]] | None = None) -> SectionMap:
    """SectionMap of the whole song from the front-end output of the lead and the (work) backing track.

    `hints` (t0, t1, 'chorus' | 'quiet') override the detected section type of the spans they cover."""
    from mix_automation.dsp.vst3_optimizer import detect_song_sections

    x = np.asarray(lead_front, dtype=np.float64)
    x = x.mean(axis=0) if x.ndim == 2 else x
    i = np.asarray(inst, dtype=np.float64)
    i = i.mean(axis=0) if i.ndim == 2 else i
    labeled, _ = detect_song_sections(x, i, sr=sr)
    labeled, changes = relabel_with_hints(labeled, hints)
    smap = build_section_map_from_spans(x, sr, tempo_bpm, labeled)
    if changes:
        smap.info["hint_relabels"] = changes
    return smap


__all__ = [
    "TYPES",
    "SectionMap",
    "build_section_map",
    "build_section_map_from_spans",
    "head_envelope",
    "lead_pauses",
    "ramped_steps",
    "relabel_with_hints",
    "sample_mask",
    "section_type",
    "snap_boundaries",
    "trims",
]
