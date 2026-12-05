"""Unit tests for v9.12.1 calm two-tier distance & reversible closed-loop controllers."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v8 import correction_eq as ceq
from mix_automation.v9 import perceptual_controller as pc
from mix_automation.v9 import perceptual_metrics as pm
from mix_automation.v9.config import V9Profile, load_v9_profile

SR = 44100


def _make_voice(
    spans: list[tuple[float, float, float]], dur_s: float, f0: float = 240.0
) -> np.ndarray:
    rng = np.random.default_rng(7)
    t = np.arange(round(dur_s * SR)) / SR
    x = rng.standard_normal(len(t)) * 1e-4
    tone = (
        1.4 * np.sin(2.0 * np.pi * f0 * t)
        + 1.0 * np.sin(2.0 * np.pi * 2 * f0 * t)
        + sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.4) for k in range(3, 14))
    )
    for a, b, g in spans:
        m = (t >= a) & (t < b)
        env = np.sin(np.pi * np.clip((t[m] - a) / max(b - a, 1e-3), 0.0, 1.0)) ** 0.25
        x[m] += g * tone[m] * env
    return (0.09 * x).astype(np.float32)


def test_v9_12_closed_loop_toggle_is_fully_reversible():
    p_on = V9Profile()
    p_off = load_v9_profile(overrides={"perceptual_closed_loop": 0.0})
    assert p_on.perceptual_closed_loop == 1.0
    assert p_off.perceptual_closed_loop == 0.0


def test_v9_12_closed_loop_eq_reduces_lowmid_bloat_and_lifts_glimpse():
    rng = np.random.default_rng(101)
    dur_s = 6.0
    n = round(dur_s * SR)
    voc = _make_voice([(0.3, 5.7, 1.0)], dur_s, f0=260.0)
    sos_hi = signal.butter(2, 1400.0, btype="highpass", fs=SR, output="sos")
    inst_m = signal.sosfilt(sos_hi, rng.standard_normal(n) * 0.07).astype(np.float32)
    inst = np.stack([inst_m, inst_m])

    _y, cfg, diag = pc.solve_closed_loop_tonal_glimpse_eq(
        voc, inst, SR, backing_density=0.35
    )
    validated = ceq.validate(cfg)
    assert validated["format"] == ceq.FORMAT
    assert diag["enabled"] is True
    assert diag["lowmid_gain_db"] <= -1.0
    assert diag["after_lm_um_p50_db"] < diag["before_lm_um_p50_db"] - 1.5
    assert diag["after_glmp_hi"] >= diag["before_glmp_hi"]


def test_v9_12_harmonic_collision_unmask_preserves_side_and_reduces_collision():
    rng = np.random.default_rng(202)
    n = 4 * SR
    t = np.arange(n) / SR
    clash = 0.08 * np.sin(2.0 * np.pi * 1200.0 * t) + 0.06 * np.sin(2.0 * np.pi * 2400.0 * t)
    mid_in = clash + 0.03 * rng.standard_normal(n)
    side_in = 0.05 * rng.standard_normal(n)
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)
    voc = (1.5 * clash).astype(np.float32)

    out, stats = pc.harmonic_collision_mid_unmask(inst, voc, SR, max_db=2.0)
    side_out = 0.5 * (out[0] - out[1])
    side_err_db = 10.0 * np.log10(
        (np.sum((side_out - side_in) ** 2) + 1e-20) / (np.sum(side_in**2) + 1e-20)
    )
    assert side_err_db < -90.0
    assert stats["mean_gr_900_4400_db"] > 0.05

    fmask = np.ones(1 + n // 512, dtype=bool)
    c_before = pm.compute_tonal_percentiles_and_collision(
        voc, mid_in.astype(np.float32), SR, fmask
    )
    c_after = pm.compute_tonal_percentiles_and_collision(
        voc, (0.5 * (out[0] + out[1])).astype(np.float32), SR, fmask
    )
    assert c_after["harmonic_collision_index"] < c_before["harmonic_collision_index"]


def test_v9_12_1_calm_distance_stabilizes_quiet_piano_without_chattering_or_pause_snap():
    rng = np.random.default_rng(303)
    dur_s = 20.0
    # Two phrases inside quiet piano section separated by a 2.0 s pause (must NOT snap to 0 dB!)
    lead = _make_voice([(0.5, 4.0, 0.9), (6.0, 9.5, 0.9), (10.5, 19.5, 1.0)], dur_s, f0=250.0)
    n = len(lead)
    inst = rng.standard_normal((2, n)).astype(np.float32) * 0.08
    inst[:, : 10 * SR] *= 0.18  # -15 dB quiet piano intro
    role_rows = [
        {"label": "01_Quiet", "orig_type": "quiet", "mix_role": "verse", "t0": 0.0, "t1": 10.0},
        {"label": "02_Chorus", "orig_type": "chorus", "mix_role": "chorus", "t0": 10.0, "t1": 20.0},
    ]
    _out, pts, info = pc.calm_two_tier_distance_control(
        lead, inst, role_rows, {"verse": -1.0, "chorus": 1.0}, SR, tempo_bpm=83.33
    )
    assert info["enabled"] is True
    assert info["before_dist_iqr_db"] > 8.0
    assert info["after_dist_iqr_db"] < info["before_dist_iqr_db"] - 4.0
    # Strict anti-chattering guarantees: slow slew rate & compact breakpoints!
    assert info["tier2_max_slew_db_s"] <= 2.1
    assert info["tier2_max_cut_db"] <= 2.05 and info["tier2_max_boost_db"] <= 2.05
    # Verify NO bounce back toward base fader (-1.0 dB) during the 4.0..6.0 s quiet-section pause!
    pause_vals = [db for t_s, db in pts["verse"] if 1.0 <= t_s <= 9.0]
    assert pause_vals and max(pause_vals) < -4.0


def test_v9_12_spatial_drr_iacc_calibration_converges_into_target_room():
    rng = np.random.default_rng(404)
    n = 4 * SR
    dry = _make_voice([(0.3, 3.7, 1.0)], 4.0, f0=260.0)
    inst = rng.standard_normal((2, n)).astype(np.float32) * 0.06
    room_w = rng.standard_normal((2, n)).astype(np.float32) * 0.008
    plate_w = rng.standard_normal((2, n)).astype(np.float32) * 0.006
    sends_adj, info = pc.calibrate_spatial_drr_iacc(
        dry, {"room": room_w, "plate": plate_w}, inst, SR, backing_density=0.35
    )
    assert info["enabled"] is True
    assert info["before_drr_db"] > 17.0
    assert info["after_drr_db"] < info["before_drr_db"] - 2.0
    assert info["after_iacc_gap_mid"] < info["before_iacc_gap_mid"]
    assert "room" in info["per_send_trim_db"] and sends_adj["room"].shape == room_w.shape
