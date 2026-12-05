"""Unit tests for v9.12.3 target-level closed-loop EQ, level-invariant collision & Audiobox fix."""

from __future__ import annotations

import numpy as np
from scipy import signal

from mix_automation.v9 import perceptual_controller as pc
from mix_automation.v9 import perceptual_metrics as pm

SR = 44100


def _make_voice(dur_s: float = 5.0, f0: float = 250.0) -> np.ndarray:
    t = np.arange(round(dur_s * SR)) / SR
    tone = (
        1.5 * np.sin(2.0 * np.pi * f0 * t)
        + 1.0 * np.sin(2.0 * np.pi * 2 * f0 * t)
        + sum(np.sin(2.0 * np.pi * f0 * k * t) / (k**1.5) for k in range(3, 14))
    )
    return (0.12 * tone).astype(np.float32)


def test_closed_loop_eq_uses_target_k_vi_lu_for_glimpse_decision():
    rng = np.random.default_rng(77)
    n = 5 * SR
    voc_loud = _make_voice(5.0, f0=250.0) * 4.5  # Unplaced vocal much louder than backing!
    # Broadband backing (low-mid + upper-mid energy, like real music)
    sos_bp = signal.butter(2, (120.0, 8000.0), btype="bandpass", fs=SR, output="sos")
    inst_m = signal.sosfilt(sos_bp, rng.standard_normal(n) * 0.06).astype(np.float32)
    inst = np.stack([inst_m, inst_m])

    # Without target_k_vi_lu, unplaced vocal looks artificially high-SNR -> glimpse_gain <= 0
    _, _, diag_unplaced = pc.solve_closed_loop_tonal_glimpse_eq(
        voc_loud, inst, SR, backing_density=0.35, target_k_vi_lu=None
    )
    # With target_k_vi_lu=-0.3, solver evaluates at true tucked ballad level -> lifts clarity!
    _, _, diag_placed = pc.solve_closed_loop_tonal_glimpse_eq(
        voc_loud, inst, SR, backing_density=0.35, target_k_vi_lu=-0.3
    )
    assert diag_placed["before_glmp_hi"] < diag_unplaced["before_glmp_hi"] - 0.15
    assert diag_placed["glimpse_gain_db"] > diag_unplaced["glimpse_gain_db"] + 0.5


def test_harmonic_collision_unmask_is_invariant_to_vocal_input_level():
    rng = np.random.default_rng(88)
    n = 4 * SR
    t = np.arange(n) / SR
    clash = 0.08 * np.sin(2.0 * np.pi * 1400.0 * t) + 0.06 * np.sin(2.0 * np.pi * 2800.0 * t)
    mid_in = clash + 0.025 * rng.standard_normal(n)
    side_in = 0.04 * rng.standard_normal(n)
    inst = np.stack([mid_in + side_in, mid_in - side_in]).astype(np.float32)

    voc_ref = (1.0 * clash).astype(np.float32)
    voc_hot = (6.0 * clash).astype(np.float32)  # +15.5 dB hotter unplaced vocal!

    _, st_ref = pc.harmonic_collision_mid_unmask(inst, voc_ref, SR, max_db=1.8)
    _, st_hot = pc.harmonic_collision_mid_unmask(inst, voc_hot, SR, max_db=1.8)
    # Level-normalized collision yields virtually identical GR regardless of unplaced gain!
    assert st_ref["max_gr_db"] > 1.2
    assert st_ref["mean_gr_900_4400_db"] > 0.05
    assert abs(st_ref["mean_gr_900_4400_db"] - st_hot["mean_gr_900_4400_db"]) < 0.02
    assert abs(st_ref["max_gr_db"] - st_hot["max_gr_db"]) < 0.02


def test_audiobox_active_chunk_selector_picks_non_overlapping_loudest_windows():
    n = 60 * SR
    stereo = np.zeros((2, n), dtype=np.float32)
    stereo[:, 20 * SR : 35 * SR] = 0.15
    chunks = pm._select_active_stereo_chunks(stereo, SR, chunk_s=15.0, max_chunks=3)
    assert len(chunks) == 3
    assert all(ch.shape == (2, 15 * SR) for ch in chunks)
    assert any(float(np.mean(np.abs(ch))) > 0.10 for ch in chunks)
