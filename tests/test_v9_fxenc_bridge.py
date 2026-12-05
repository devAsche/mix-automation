"""Unit tests for v9.12.2 symmetric choir widening & Fx-Encoder++ manifold bridge."""

from __future__ import annotations

import numpy as np

from mix_automation.v9 import fx_encoder_bridge as fxb
from mix_automation.v9.harmony import _assign_non_center_pans


def test_symmetric_choir_and_harmony_pan_never_biases_left():
    assert _assign_non_center_pans(1, max_width=0.80) == [0.0]
    assert _assign_non_center_pans(2, max_width=0.70) == [-0.7, 0.7]
    assert _assign_non_center_pans(3, max_width=0.70) == [-0.7, 0.7, 0.0]
    for n in range(1, 8):
        pans = _assign_non_center_pans(n, max_width=0.70, min_offset=0.36)
        assert len(pans) == n and abs(sum(pans)) < 1e-6


def test_fx_encoder_manifold_scoring_ranks_near_pro_higher():
    rng = np.random.default_rng(42)
    base_pro = np.zeros(128, dtype=np.float64)
    base_pro[0] = 1.0

    pro_embs: dict[str, np.ndarray] = {}
    for i in range(8):
        v = base_pro + 0.03 * rng.standard_normal(128)
        pro_embs[f"pro_{i}"] = v / np.linalg.norm(v)

    near_q = base_pro + 0.02 * rng.standard_normal(128)
    near_q /= np.linalg.norm(near_q)
    far_q = np.zeros(128, dtype=np.float64)
    far_q[1] = 1.0

    s_near = fxb.score_embedding_against_manifold(near_q, pro_embs, anchor_emb=base_pro)
    s_far = fxb.score_embedding_against_manifold(far_q, pro_embs, anchor_emb=base_pro)

    assert s_near["pro_top5_cos"] > s_far["pro_top5_cos"] + 0.5
    assert s_near["pro_centroid_cos"] > s_far["pro_centroid_cos"] + 0.5
    assert s_near["eva_anchor_cos"] > 0.7
    assert s_near["pro_ref_count"] == 8


def test_fx_encoder_bridge_gracefully_handles_missing_venv(tmp_path):
    embs, meta = fxb.extract_fx_embeddings_batch(
        [{"key": "demo", "path": tmp_path / "none.wav"}],
        fxenc_python=tmp_path / "missing_python.exe",
    )
    assert embs == {}
    assert meta["available"] is False
