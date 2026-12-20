"""Harmony pitch check: key parsing, scale arithmetic, per-note verdicts, Praat correction."""

from __future__ import annotations

import numpy as np
import pytest

from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.harmony_pitch import (
    Key,
    NoteCheck,
    check_lane,
    correct_lane,
    lane_scale_steps,
    pitch_track_midi,
    scale_step,
    snap_to_scale,
)

SR = 44100


def test_key_parse() -> None:
    assert Key.parse("F# minor") == Key(6, "minor")
    assert Key.parse("Gb major") == Key(6, "major")
    assert Key.parse("f#m") == Key(6, "minor")
    assert Key.parse("C") == Key(0, "major")
    with pytest.raises(ValueError):
        Key.parse("H dur")


def test_scale_steps_follow_the_scale() -> None:
    c = Key(0, "major")
    assert scale_step(64, 4, c) == 71  # E -> B: perfect 5th
    assert scale_step(59, 4, c) == 65  # B -> F: diminished 5th inside C major
    assert scale_step(60, 2, c) == 64  # C -> E: major 3rd
    assert scale_step(62, 2, c) == 65  # D -> F: minor 3rd
    assert scale_step(60, -2, c) == 57  # C -> A below
    assert scale_step(60, 7, c) == 72
    fsm = Key(6, "minor")
    assert scale_step(61, 4, fsm) == 68  # C# -> G# in F# minor
    assert snap_to_scale(60.49, fsm) == 61  # C3+49c snaps to C# (C is not in F# minor)


def test_local_key_follows_a_borrowed_chord() -> None:
    from mix_automation.v11_2.harmony_pitch import local_key

    fs = Key(6, "major")  # F# G# A# B C# D# E#
    e_major = np.zeros(12)
    e_major[[4, 8, 11]] = 1.0  # E G# B
    loc = local_key(fs, e_major)
    assert 4 in loc.pcs and 5 not in loc.pcs  # E# -> E under the E chord
    assert loc.borrowed == ("F->E",)
    assert local_key(fs, np.zeros(12)) == fs
    fs_triad = np.zeros(12)
    fs_triad[[6, 10, 1]] = 1.0
    assert local_key(fs, fs_triad) == fs  # diatonic chord: no change


def test_lane_names() -> None:
    assert lane_scale_steps("harm+5", "upper_harm") == 4
    assert lane_scale_steps("harm2+3", "upper_harm") == 2
    assert lane_scale_steps("hamo-3", "lower_harm") == -2
    assert lane_scale_steps("harm superoc", "super_octave") == 7
    assert lane_scale_steps("harm suboc", "sub_octave") == -7
    assert lane_scale_steps("hamo", "harmony") is None


def _track(segments: list[tuple[float, float]]) -> tuple[np.ndarray, np.ndarray]:
    """(times, midi) with each (midi, seconds) segment followed by a 50 ms unvoiced gap."""
    step = K.PITCH_STEP_S
    vals: list[float] = []
    for m, dur in segments:
        vals += [m] * round(dur / step) + [np.nan] * round(0.05 / step)
    arr = np.asarray(vals)
    return np.arange(arr.size) * step, arr


def test_verdicts_per_note() -> None:
    key = Key(0, "major")
    lead = [(60.0, 0.3), (62.0, 0.3), (64.0, 0.3), (65.0, 0.3)]  # C D E F
    harm = [(67.0, 0.3), (70.0, 0.3), (72.0, 0.3), (72.3, 0.3)]  # G [A#: off scale] [C: B expected] [C +30c]
    t, lm = _track(lead)
    _, hm = _track(harm)
    checks, steps = check_lane("harm+5", 4, t, hm, lm, key, np.asarray([0.0]))
    assert steps == 4
    assert [c.verdict for c in checks] == ["ok", "off_scale", "wrong_interval", "out_of_tune"]
    assert checks[1].target == 69 and checks[1].correction_st == pytest.approx(-1.0)
    assert checks[2].target == 71 and checks[2].correction_st == pytest.approx(-1.0)
    assert checks[3].correction_st == pytest.approx(-0.3)
    inferred, steps_inf = check_lane("hamo", None, t, hm, lm, key, np.asarray([0.0]))
    assert steps_inf == 4 and [c.verdict for c in inferred] == [c.verdict for c in checks]


def _tone(midi: float, dur: float) -> np.ndarray:
    f0 = 440.0 * 2 ** ((midi - 69) / 12)
    tt = np.arange(int(dur * SR)) / SR
    return sum(np.sin(2 * np.pi * h * f0 * tt) / h for h in range(1, 12)) * 0.1


def test_correction_moves_only_the_flagged_note() -> None:
    gap = np.zeros(int(0.2 * SR))
    x = np.concatenate([gap, _tone(57.0, 0.6), gap, _tone(58.0, 0.6), gap])  # A3, then A#3 sung by mistake
    a1 = (gap.size * 2 + int(0.6 * SR)) / SR
    bad = NoteCheck("harm", a1, a1 + 0.6, 2, 54.0, 54, 58.0, 57, -1.0, "off_scale")
    y, n_fixed = correct_lane(x, SR, [bad])
    assert n_fixed == 1
    first = slice(0, int((a1 - 0.05) * SR))
    assert np.array_equal(y[first], x[first].astype(np.float32))  # untouched outside the fixed note
    t, m = pitch_track_midi(y, SR)
    core = (t > a1 + 0.15) & (t < a1 + 0.45)
    assert abs(float(np.nanmedian(m[core])) - 57.0) < 0.15


def test_fuse_lead_pitch_folds_octaves_and_fills_gaps() -> None:
    from mix_automation.v11_2.harmony_pitch import fuse_lead_pitch

    raw = np.asarray([60.4, 60.4, 62.3, np.nan, 64.0])
    exp = np.asarray([60.0, 48.1, np.nan, 65.0, 76.0])  # tuned, octave error, gap, reverb tail, octave error
    fused, share = fuse_lead_pitch(raw, exp)
    assert fused[0] == pytest.approx(60.0) and fused[1] == pytest.approx(60.1) and fused[4] == pytest.approx(64.0)
    assert fused[2] == pytest.approx(62.3)  # export silent there: raw take
    assert np.isnan(fused[3])  # raw take unvoiced: no lead (reverb tails do not count)
    assert share == pytest.approx(3 / 4)


def test_lead_off_scale_is_unclear_and_never_fixed() -> None:
    key = Key(0, "major")
    t, lm = _track([(61.0, 0.3), (60.0, 0.3)])  # C# (not in C major), then C
    _, hm = _track([(68.0, 0.3), (66.0, 0.3)])  # G#?, F# (off scale under a clear lead)
    checks, _ = check_lane("harm+5", 4, t, hm, lm, key, np.asarray([0.0]))
    assert [c.verdict for c in checks] == ["lead_unclear", "off_scale"]
    _y, n_fixed = correct_lane(np.zeros(SR), SR, [checks[0]])
    assert n_fixed == 0
