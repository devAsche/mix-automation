"""v11.2 harmony lanes: discovery, roles, fader rule, preset."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

from mix_automation.v11.models import V11FeatureFlags
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.harmony import discover_harmony_lanes, lane_display_name, lane_fader_db

SR = 44100


def _tone(f0: float, dur_s: float, start_s: float, total_s: float) -> np.ndarray:
    x = np.zeros(int(total_s * SR), dtype=np.float32)
    t = np.arange(int(dur_s * SR)) / SR
    i0 = int(start_s * SR)
    x[i0 : i0 + t.size] = 0.1 * np.sin(2 * np.pi * f0 * t)
    return x


def test_harmony_lanes_in_v11_2_base_only() -> None:
    assert V11FeatureFlags.v11_2_base().harmony_lanes
    assert V11FeatureFlags.v11_2_m5().harmony_lanes
    assert not V11FeatureFlags().harmony_lanes
    assert not V11FeatureFlags.legacy_v11_0().harmony_lanes


def test_lane_display_name() -> None:
    assert lane_display_name("demon's shot(開発用) - harm+5") == "harm+5"
    assert lane_display_name("hamo_up") == "hamo_up"


def test_lane_fader_rule_and_s1_limit() -> None:
    g, lim = lane_fader_db(-20.0, -30.0, K.HARMONY_REL_LEAD_DB)
    assert abs(g - (-20.0 + K.HARMONY_REL_LEAD_DB + 30.0)) < 1e-9 and not lim
    g, lim = lane_fader_db(-20.0, -60.0, K.OCTAVE_REL_LEAD_DB)
    assert g == K.S1_FADER_MAX_DB and lim


def test_discover_lanes_roles_and_alignment(tmp_path: Path) -> None:
    song = tmp_path / "song"
    song.mkdir()
    total = 3.0
    sf.write(song / "song - inst.wav", np.zeros((int(total * SR), 2), dtype=np.float32), SR)
    lead = _tone(220.0, 1.0, 0.5, total)
    sf.write(song / "song - main1.wav", lead, SR)
    sf.write(song / "song - harm+5.wav", _tone(330.0, 1.0, 0.5, total), SR)
    sf.write(song / "song - harm superoc.wav", _tone(440.0, 1.0, 0.5, total), SR)
    left = _tone(330.0, 1.0, 0.5, total)
    sf.write(song / "song - choir.wav", np.stack([left, 0.5 * left], axis=1), SR)
    sf.write(song / "song - harm2+5.wav", np.zeros(int(total * SR), dtype=np.float32), SR)  # silent: skipped

    lanes = discover_harmony_lanes(song, SR, lead.size - 100, lead)
    by_name = {ln.name: ln for ln in lanes}
    assert set(by_name) == {"harm+5", "harm superoc", "choir"}
    assert by_name["harm+5"].role == "upper_harm"
    assert by_name["harm superoc"].role == "super_octave"
    assert by_name["harm superoc"].rel_lead_db == K.OCTAVE_REL_LEAD_DB
    assert by_name["harm+5"].rel_lead_db == K.HARMONY_REL_LEAD_DB
    assert by_name["choir"].stereo and not by_name["harm+5"].stereo
    assert all(ln.audio.shape[-1] == lead.size - 100 for ln in lanes)
    sl = by_name["choir"].sliced(10, 110)
    assert sl.audio.shape == (2, 100)
