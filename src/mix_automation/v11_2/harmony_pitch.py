"""Harmony pitch check: is each sung harmony note the intended scale interval from the lead?

A harmony lane named "+5" is a scale 5th above the lead (4 scale steps), "+3" a scale 3rd, "-3" a
scale 3rd below, octave lanes are 7 steps. For every harmony note (a Melodyne-blob sized pitch
segment, judged on its steady centre so scoops and glides do not count) the lead's note at that
moment is snapped to the song's scale, the intended harmony note is that many scale steps away,
and the sung note is judged:

  off_scale       the sung note is not in the scale (with or without a lead under it)
  wrong_interval  in the scale, but not the named interval (e.g. a 4th where "+5" asks for a 5th)
  out_of_tune     right note, but further than INTERVAL_TOL_CENTS from it
  lead_unclear    the lead under it is itself nearer an out-of-scale semitone (or the gap exceeds half
                  an octave): the intended note is undefined, so it is listed but never auto-fixed
  ok / no_lead    otherwise

Strict by default: the declared key's scale. Optionally (``chroma_at``, CLI --follow-backing-chords)
"the scale" is local: where the off-vocal plays a borrowed chord (e.g. E major in F# major), a scale
degree whose chromatic neighbour is one of the backing's TRIAD_SIZE strongest pitch classes (and the
degree itself is not) is replaced by that neighbour for the notes under that chord (E# -> E).

``fuse_lead_pitch`` builds the lead reference from a corrected lead export (e.g. Melodyne applied,
possibly with reverb in it) and the raw take: the export's pitch wherever it is found, folded to
the raw take's octave, the raw take's pitch where the export has none, raw voicing only.

``correct_lane`` moves only the flagged notes onto their intended pitch with Praat's PSOLA
(formants kept) and leaves every other sample of the take untouched.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import asdict, dataclass

import numpy as np

from mix_automation.v11_2 import constants as K

NOTE_NAMES = ("C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B")
_FLAT_TO_SHARP = {"DB": "C#", "EB": "D#", "GB": "F#", "AB": "G#", "BB": "A#", "CB": "B", "FB": "E"}
FLAGGED = ("off_scale", "wrong_interval", "out_of_tune")
OCTAVE_ROLES_STEPS = {"super_octave": 1, "sub_octave": -1}


@dataclass(frozen=True)
class Key:
    tonic: int  # pitch class 0..11
    mode: str  # "major" | "minor"
    alter: tuple[int, ...] = ()  # per-degree semitone change of a local (borrowed-chord) scale

    @property
    def scale(self) -> tuple[int, ...]:
        steps = K.MAJOR_SCALE_ST if self.mode == "major" else K.MINOR_SCALE_ST
        alt = self.alter or (0,) * len(steps)
        return tuple(int(s) + int(a) for s, a in zip(steps, alt, strict=True))

    @property
    def pcs(self) -> tuple[int, ...]:
        return tuple((self.tonic + s) % int(K.SEMITONES_PER_OCTAVE) for s in self.scale)

    @property
    def name(self) -> str:
        return f"{NOTE_NAMES[self.tonic]} {self.mode}"

    @property
    def borrowed(self) -> tuple[str, ...]:
        """Altered degrees as 'E#->E' strings (empty for the plain key)."""
        base = Key(self.tonic, self.mode)
        return tuple(f"{NOTE_NAMES[a]}->{NOTE_NAMES[b]}" for a, b in zip(base.pcs, self.pcs, strict=True) if a != b)


    @classmethod
    def parse(cls, text: str) -> Key:
        """'F# minor', 'Gb major', 'F#m', 'a minor' ..."""
        t = unicodedata.normalize("NFKC", text).strip().replace("♯", "#").replace("♭", "b")
        m = re.match(r"^(?P<root>[A-Ga-g][#b]?)\s*(?P<mode>major|minor|maj|min|m)?$", t, re.IGNORECASE)
        if not m:
            raise ValueError(f"unreadable key {text!r} (e.g. 'F# minor')")
        root = m.group("root").upper()
        root = _FLAT_TO_SHARP.get(root, root).replace("B#", "C").replace("E#", "F")
        mode_s = (m.group("mode") or "major").lower()
        return cls(NOTE_NAMES.index(root), "minor" if mode_s in ("minor", "min", "m") else "major")


def local_key(key: Key, chroma12: np.ndarray) -> Key:
    """The key with degrees swapped to the backing chord's tones (see module docstring)."""
    octv = int(K.SEMITONES_PER_OCTAVE)
    c = np.asarray(chroma12, dtype=np.float64)
    if c.size != octv or not np.any(c > 0.0):
        return key
    strong = {int(i) for i in np.argsort(c)[::-1][: int(K.TRIAD_SIZE)]}
    plain = Key(key.tonic, key.mode)
    base_pcs, base = plain.pcs, plain.scale
    pcs = list(base_pcs)
    alter = [0] * len(pcs)
    # Mixture lowers degrees in major (bIII, bVI, bVII); minor keys raise them (harmonic / melodic minor)
    for step in ((-1, 1) if key.mode == "major" else (1, -1)):
        for d, p in enumerate(base_pcs):
            if alter[d] or p in strong:
                continue
            q = (p + step) % octv
            if q in strong and q not in pcs and 0 < base[d] + step < octv:
                pcs[d] = q
                alter[d] = step
    return Key(key.tonic, key.mode, tuple(alter)) if any(alter) else plain


def note_name(midi: float) -> str:
    r = round(midi)
    return f"{NOTE_NAMES[r % int(K.SEMITONES_PER_OCTAVE)]}{r // int(K.SEMITONES_PER_OCTAVE) - 1}"


def detect_key(backing_mono: np.ndarray, sr: int) -> tuple[Key, float, float]:
    """(key, profile correlation, tuning offset in semitones) from the off-vocal's chroma."""
    import librosa

    y = np.asarray(backing_mono, dtype=np.float32)
    tuning = float(librosa.estimate_tuning(y=y, sr=sr))
    chroma = librosa.feature.chroma_cqt(y=y, sr=sr, tuning=tuning).mean(axis=1)
    best = (-np.inf, Key(0, "major"))
    for mode, prof in (("major", K.KK_MAJOR_PROFILE), ("minor", K.KK_MINOR_PROFILE)):
        p = np.asarray(prof)
        for k in range(int(K.SEMITONES_PER_OCTAVE)):
            r = float(np.corrcoef(chroma, np.roll(p, k))[0, 1])
            if r > best[0]:
                best = (r, Key(k, mode))
    return best[1], best[0], tuning


def pitch_track_midi(x: np.ndarray, sr: int, tuning_st: float = 0.0) -> tuple[np.ndarray, np.ndarray]:
    """(times_s, MIDI pitch or NaN) by Praat autocorrelation, in the backing's tuning."""
    import librosa
    import parselmouth

    snd = parselmouth.Sound(np.asarray(x, dtype=np.float64), sampling_frequency=float(sr))
    p = snd.to_pitch_ac(time_step=K.PITCH_STEP_S, pitch_floor=K.SINGING_F0_MIN_HZ, pitch_ceiling=K.SINGING_F0_MAX_HZ)
    f = np.asarray(p.selected_array["frequency"], dtype=np.float64)
    midi = np.full(f.size, np.nan)
    v = f > 0.0
    midi[v] = librosa.hz_to_midi(f[v]) - tuning_st
    return np.asarray(p.xs(), dtype=np.float64), midi


@dataclass(frozen=True)
class Note:
    start_s: float
    end_s: float
    core: tuple[int, int]  # frame range used for the note's pitch
    midi: float


def segment_notes(times: np.ndarray, midi: np.ndarray) -> list[Note]:
    """Voiced runs split where the pitch leaves the running note median for NOTE_SPLIT_HOLD_S."""
    hold = max(1, round(K.NOTE_SPLIT_HOLD_S / K.PITCH_STEP_S))
    notes: list[Note] = []

    def close(frames: list[int]) -> None:
        if not frames or (times[frames[-1]] - times[frames[0]]) < K.NOTE_MIN_S:
            return
        n = len(frames)
        cut = round(n * (1.0 - K.NOTE_CORE_FRACTION) * 0.5)
        a, b = frames[cut], frames[max(cut, n - 1 - cut)]
        notes.append(Note(float(times[frames[0]]), float(times[frames[-1]]), (a, b + 1), float(np.median(midi[a : b + 1]))))

    cur: list[int] = []
    away: list[int] = []
    for i, m in enumerate(midi):
        if not np.isfinite(m):
            close(cur + away)
            cur, away = [], []
            continue
        if not cur:
            cur = [i]
            continue
        if abs(m - float(np.median(midi[cur]))) > K.NOTE_SPLIT_ST:
            away.append(i)
            if len(away) >= hold:
                close(cur)
                cur, away = away, []
        else:
            cur += away + [i]
            away = []
    close(cur + away)
    return notes


def lane_scale_steps(name: str, role: str) -> int | None:
    """Scale steps from the lead named by the lane: '+5' -> 4, '-3' -> -2, octave lanes -> +-7."""
    if role in OCTAVE_ROLES_STEPS:
        return OCTAVE_ROLES_STEPS[role] * int(K.SCALE_STEPS_PER_OCTAVE)
    m = re.search(r"([+-])\s*(\d+)", unicodedata.normalize("NFKC", name))
    if not m:
        return None
    n = int(m.group(2))
    if n <= 1:
        return None
    sign = 1 if m.group(1) == "+" else -1
    return sign * (n - 1)


def snap_to_scale(midi: float, key: Key) -> int:
    """Nearest MIDI note whose pitch class is in the scale."""
    base = int(np.floor(midi))
    cands = [base + d for d in range(-int(K.SEMITONES_PER_OCTAVE) // 2, int(K.SEMITONES_PER_OCTAVE) // 2 + 1)]
    cands = [c for c in cands if c % int(K.SEMITONES_PER_OCTAVE) in key.pcs]
    return min(cands, key=lambda c: (abs(c - midi), c))


def scale_step(note: int, steps: int, key: Key) -> int:
    """The scale tone ``steps`` scale steps away from the in-scale MIDI ``note``."""
    n_steps = int(K.SCALE_STEPS_PER_OCTAVE)
    octv = int(K.SEMITONES_PER_OCTAVE)
    idx = key.pcs.index(note % octv)
    rel = (note - key.tonic) - key.scale[idx]  # MIDI of the scale's tonic in this octave
    j = idx + steps
    return int(rel + key.scale[j % n_steps] + octv * (j // n_steps) + key.tonic)


@dataclass(frozen=True)
class NoteCheck:
    lane: str
    start_s: float
    end_s: float
    syllable: int
    lead_midi: float
    lead_note: int
    harm_midi: float
    target: int
    correction_st: float
    verdict: str
    borrowed: tuple[str, ...] = ()

    @property
    def lead_dev_cents(self) -> float:
        return (self.lead_midi - self.lead_note) * K.CENTS_PER_SEMITONE if np.isfinite(self.lead_midi) else float("nan")

    def to_dict(self) -> dict:
        d = asdict(self)
        d["lead_dev_cents"] = round(self.lead_dev_cents, 1) if np.isfinite(self.lead_dev_cents) else None
        return d


def check_lane(
    lane: str,
    steps: int | None,
    harm_t: np.ndarray,
    harm_midi: np.ndarray,
    lead_midi: np.ndarray,
    key: Key,
    syllable_onsets_s: np.ndarray,
    chroma_at=None,  # type: ignore[no-untyped-def]  # (t0, t1) -> 12-bin backing chroma, for local scales
) -> tuple[list[NoteCheck], int]:
    """Judge every note of one harmony lane. ``lead_midi`` is on the same frame grid as ``harm_midi``.
    ``steps`` None = infer from the lane's most common scale-step interval. Returns (checks, steps used)."""
    base_key = key
    notes = segment_notes(harm_t, harm_midi)
    pairs: list[tuple[Note, float]] = []
    for nt in notes:
        a, b = nt.core
        lv = lead_midi[a:b]
        lv = lv[np.isfinite(lv)]
        enough = lv.size * K.PITCH_STEP_S >= K.NOTE_MIN_S * K.NOTE_CORE_FRACTION
        pairs.append((nt, float(np.median(lv)) if enough else float("nan")))
    if steps is None:
        obs = []
        for nt, lm in pairs:
            if np.isfinite(lm):
                ln = snap_to_scale(lm, key)
                hn = snap_to_scale(nt.midi, key)
                obs.append(_steps_between(ln, hn, key))
        steps = max(set(obs), key=obs.count) if obs else 0
    out: list[NoteCheck] = []
    for nt, lm in pairs:
        key = local_key(base_key, chroma_at(nt.start_s, nt.end_s)) if chroma_at is not None else base_key
        syl = int(np.searchsorted(syllable_onsets_s, nt.start_s + K.ONSET_PRE_S))
        in_scale = round(nt.midi) % int(K.SEMITONES_PER_OCTAVE) in key.pcs
        if np.isfinite(lm):
            ln = snap_to_scale(lm, key)
            target = scale_step(ln, steps, key)
            dev = nt.midi - target
            if abs(lm - ln) >= 0.5 or abs(dev) > K.SEMITONES_PER_OCTAVE / 2.0:
                # the lead itself sits nearer an out-of-scale semitone, or the gap exceeds half an octave
                # (a reference error): the intended harmony note is not defined -> listed, never auto-fixed
                verdict = "lead_unclear"
            elif abs(dev) >= 0.5:  # half a semitone or more: nearer to another note
                verdict = "wrong_interval" if in_scale else "off_scale"
            elif abs(dev) * K.CENTS_PER_SEMITONE > K.INTERVAL_TOL_CENTS:
                verdict = "out_of_tune"
            else:
                verdict = "ok"
        else:
            ln = -1
            target = snap_to_scale(nt.midi, key)
            dev = nt.midi - target
            verdict = "no_lead" if in_scale else "off_scale"
        out.append(NoteCheck(lane, nt.start_s, nt.end_s, syl, lm, ln, nt.midi, target, -dev, verdict, key.borrowed))
    return out, steps


def fuse_lead_pitch(raw_midi: np.ndarray, export_midi: np.ndarray) -> tuple[np.ndarray, float]:
    """Lead reference on the raw take's frame grid: export pitch (octave-folded to the raw take) where
    found, raw pitch elsewhere, unvoiced where the raw take is unvoiced. Returns (pitch, export share)."""
    octv = K.SEMITONES_PER_OCTAVE
    k = min(raw_midi.size, export_midi.size)
    raw, ex = raw_midi[:k], export_midi[:k]
    both = np.isfinite(raw) & np.isfinite(ex)
    out = raw.copy()
    out[both] = ex[both] - octv * np.round((ex[both] - raw[both]) / octv)
    voiced = int(np.count_nonzero(np.isfinite(raw)))
    return out, (float(np.count_nonzero(both)) / voiced if voiced else 0.0)


def _steps_between(low: int, high: int, key: Key) -> int:
    octv = int(K.SEMITONES_PER_OCTAVE)
    n_steps = int(K.SCALE_STEPS_PER_OCTAVE)

    def idx(n: int) -> int:
        return key.pcs.index(n % octv) + n_steps * ((n - key.tonic) // octv)

    return idx(high) - idx(low)


def correct_lane(x: np.ndarray, sr: int, checks: list[NoteCheck]) -> tuple[np.ndarray, int]:
    """Move the flagged notes onto their intended pitch (Praat PSOLA, formants kept). Samples outside
    the flagged notes (plus FIX_RAMP_S crossfades) are returned untouched. Returns (audio, notes fixed)."""
    import parselmouth
    from parselmouth.praat import call

    todo = [c for c in checks if c.verdict in FLAGGED and abs(c.correction_st) > 0.0]
    x = np.asarray(x, dtype=np.float64)
    if not todo:
        return x.astype(np.float32), 0
    snd = parselmouth.Sound(x, sampling_frequency=float(sr))
    manip = call(snd, "To Manipulation", K.PITCH_STEP_S * 2.0, K.SINGING_F0_MIN_HZ, K.SINGING_F0_MAX_HZ)
    tier = call(manip, "Extract pitch tier")
    n_pts = int(call(tier, "Get number of points"))
    pts = [(float(call(tier, "Get time from index", i)), float(call(tier, "Get value at index", i))) for i in range(1, n_pts + 1)]
    call(tier, "Remove points between", 0.0, x.size / float(sr) + 1.0)
    ramp = K.FIX_RAMP_S

    def ratio_at(t: float) -> float:
        for c in todo:
            if c.start_s - ramp <= t <= c.end_s + ramp:
                w = min(1.0, (t - (c.start_s - ramp)) / ramp, ((c.end_s + ramp) - t) / ramp)
                return float(2.0 ** (w * c.correction_st / K.SEMITONES_PER_OCTAVE))
        return 1.0

    for t, f in pts:
        call(tier, "Add point", t, f * ratio_at(t))
    call([manip, tier], "Replace pitch tier")
    y = np.asarray(call(manip, "Get resynthesis (overlap-add)").values[0], dtype=np.float64)
    y = np.pad(y, (0, max(0, x.size - y.size)))[: x.size]
    out = x.copy()
    r = max(1, round(ramp * sr))
    for c in todo:
        a = max(0, round((c.start_s - ramp) * sr))
        b = min(x.size, round((c.end_s + ramp) * sr))
        if b - a <= 2 * r:
            continue
        w = np.ones(b - a)
        w[:r] = np.linspace(0.0, 1.0, r)
        w[-r:] = np.linspace(1.0, 0.0, r)
        out[a:b] = (1.0 - w) * x[a:b] + w * y[a:b]
    return out.astype(np.float32), len(todo)
