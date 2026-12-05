"""Unit tests for v9.10.0 multi-song generalization (Eva preserved + ballad/mid-pop fixes)."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import V9Profile, adapt_profile_for_backing_density
from mix_automation.v9.harmony import _assign_non_center_pans

SR = 44100


def _harmonic_voice(
    spans_levels: list[tuple[float, float, float]],
    dur_s: float,
    f0: float = 220.0,
    sr: int = SR,
    noise_floor: float = 1e-4,
) -> np.ndarray:
    rng = np.random.default_rng(42)
    t = np.arange(int(dur_s * sr)) / sr
    x = rng.standard_normal(len(t)) * noise_floor
    tone = sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.1) for k in range(1, 10))
    for a, b, g in spans_levels:
        m = (t >= a) & (t < b)
        ramp = np.sin(np.pi * np.clip((t[m] - a) / max(b - a, 1e-3), 0.0, 1.0)) ** 0.25
        x[m] += g * tone[m] * ramp
    return (0.12 * x).astype(np.float32)


def test_v9_10_density_adaptation_preserves_eva_and_softens_ballad():
    base = V9Profile()
    eva_prof = adapt_profile_for_backing_density(base, 0.762)
    mid_prof = adapt_profile_for_backing_density(base, 0.45)
    bal_prof = adapt_profile_for_backing_density(base, 0.322)

    assert eva_prof == base
    assert bal_prof.rcomp1_attack_ms > eva_prof.rcomp1_attack_ms + 5.0
    assert bal_prof.cla76_mix_chorus < mid_prof.cla76_mix_chorus < eva_prof.cla76_mix_chorus
    assert bal_prof.la2a_gr_chorus_db < eva_prof.la2a_gr_chorus_db - 0.8
    assert bal_prof.vocal_bus_clip_gr_db < 0.2
    assert bal_prof.inst_unmask_max_db < 1.2
    assert bal_prof.space_backing_follow_max_db < 3.5
    assert bal_prof.master_target_lufs < -9.8


def test_v9_10_paz_lowmid_tilt_clears_chesty_vocal_over_bright_backing():
    rng = np.random.default_rng(303)
    t = np.arange(6 * SR) / SR
    chesty_vocal = (
        0.16 * np.sin(2.0 * np.pi * 320.0 * t)
        + 0.14 * np.sin(2.0 * np.pi * 480.0 * t)
        + 0.035 * np.sin(2.0 * np.pi * 2400.0 * t)
        + 0.004 * rng.standard_normal(len(t))
    ).astype(np.float32)
    sos_hi = signal.butter(2, 1800.0, btype="highpass", fs=SR, output="sos")
    bright_inst = signal.sosfilt(sos_hi, rng.standard_normal((2, len(t))) * 0.06).astype(np.float32)

    cfg = v9_dsp.backing_guided_eq_profile(
        chesty_vocal, bright_inst, SR, section_tag="chorus", backing_density=0.35
    )
    src = cfg["source"]
    tags = {p["tag"] for p in src["peaks"]}
    assert src["lowmid_vs_um_vi_excess_db"] > 3.0
    assert "paz_lowmid_tilt_clear" in tags
    assert src["lowmid_tilt_cut_db"] <= -1.5
    assert "core_body_restore" not in tags
    assert src["body_restore_db"] == 0.0


def test_v9_10_quiet_piano_intro_does_not_explode_over_backing():
    rng = np.random.default_rng(404)
    lead = _harmonic_voice([(0.5, 9.5, 0.9), (10.5, 19.5, 1.0)], 20.0, noise_floor=2e-4)
    inst = rng.standard_normal((2, len(lead))).astype(np.float32) * 0.07
    inst[:, : 10 * SR] *= 0.20
    role_rows = [
        {"label": "01_Quiet", "orig_type": "quiet", "mix_role": "verse", "t0": 0.0, "t1": 10.0},
        {"label": "02_Chorus", "orig_type": "chorus", "mix_role": "chorus", "t0": 10.0, "t1": 20.0},
    ]
    out, _pts, stats = v9_dsp.compute_phrase_distance_automation(
        lead,
        inst,
        role_rows,
        {"verse": -2.0, "chorus": 1.0},
        SR,
        strength=0.68,
        max_boost_db=3.0,
        max_cut_db=5.5,
    )
    q_in = float(np.sqrt(np.mean(lead[2 * SR : 8 * SR] ** 2)))
    q_out = float(np.sqrt(np.mean(out[2 * SR : 8 * SR] ** 2)))
    drop_db = 20.0 * np.log10((q_out + 1e-12) / (q_in + 1e-12))
    assert drop_db < -3.0
    assert stats["after_eff_vi_p90_p10_db"] < stats["before_eff_vi_p90_p10_db"] - 2.5


def test_v9_10_harmony_pans_never_hit_dead_center():
    for count in (1, 2, 3, 4, 5, 6, 7):
        pans = _assign_non_center_pans(count, max_width=0.70, min_offset=0.36)
        assert len(pans) == count
        # Strict L/R balance: sum of pans is always 0.0 (never lopsided Left-only choir!)
        assert abs(sum(pans)) < 1e-6, f"asymmetric pans for count={count}: {pans}"
        if count == 1:
            assert pans == [0.0]
        elif count % 2 == 0:
            assert all(abs(p) >= 0.35 for p in pans)
