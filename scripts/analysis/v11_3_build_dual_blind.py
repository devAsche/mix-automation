"""Build the full-track dual-recipe blind head-to-head console (Opus v11.3 vs Carbon v11.3).

Reads full-length renders from ``data/outputs_v11/dual_v11_3/<song>/{opus_v11_3,carbon_v11_3}/``,
cuts two 15-second sung excerpts (Section A: Verse / Early, Section B: Chorus / Climax) from the
exact full-length waveforms, prepares both:
  1. As-rendered commercial balance (-14.0 LUFS integrated 2mix)
  2. Vocal-loudness-matched balance (-14.0 LUFS with identical vocal-to-backing K-weighted ratio)
plus full-length -14 LUFS streams and stems for the blind 1-knob vocal-depth trim tab.
"""

from __future__ import annotations

import json
import secrets
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf

from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v11.analyzer import (
    _frame_rms_db,
    _noise_floor_gate_db,
    _to_mono,
    _to_stereo_2xn,
)

ROOT = Path(__file__).resolve().parents[2]
DUAL_ROOT = ROOT / "data" / "outputs_v11" / "dual_v11_3"
SONGS = ("snow mile", "エバ", "demon's shot", "Fall in Love")
RECIPES = ("opus_v11_3", "carbon_v11_3")
CLIP_DUR_S = 15.0
TARGET_LUFS = -14.0


def _read_st(path: Path) -> tuple[np.ndarray, int]:
    audio, sr = sf.read(str(path), dtype="float32", always_2d=True)
    return _to_stereo_2xn(audio.T), int(sr)


def _norm_lufs(st: np.ndarray, sr: int, target_lufs: float = TARGET_LUFS, mask: np.ndarray | None = None) -> np.ndarray:
    a = np.asarray(st, dtype=np.float64)
    kx = v8_dsp.k_weight(a, sr)
    sel = kx[:, mask] if (mask is not None and np.any(mask)) else kx
    cur = float(v8_dsp.lufs_ungated(float(np.sum(np.mean(sel**2, axis=1)))))
    if not np.isfinite(cur) or cur < -70.0:
        return a.astype(np.float32)
    g = 10.0 ** ((target_lufs - cur) / 20.0)
    out = a * g
    pk = float(np.max(np.abs(out)))
    if pk > 0.985:
        out *= 0.985 / pk
    return out.astype(np.float32)


def _fade_edges(st: np.ndarray, sr: int, fade_ms: float = 25.0) -> np.ndarray:
    out = st.copy()
    nf = min(max(8, round(sr * fade_ms / 1000.0)), out.shape[1] // 4)
    w = 0.5 * (1.0 - np.cos(np.pi * np.arange(nf, dtype=np.float32) / float(nf)))
    out[:, :nf] *= w[None, :]
    out[:, -nf:] *= w[::-1][None, :]
    return out


def _pick_two_sung_windows(vocal_st: np.ndarray, mix_st: np.ndarray, sr: int, dur_s: float = CLIP_DUR_S) -> list[dict[str, Any]]:
    """Pick two non-overlapping 15s windows with strong vocal presence: early/verse and chorus/climax."""
    vm = _to_mono(vocal_st).astype(np.float64)
    mm = _to_mono(mix_st).astype(np.float64)
    hop_s = 0.25
    vr = _frame_rms_db(vm, sr, win_ms=500.0, hop_ms=250.0)
    mr = _frame_rms_db(mm, sr, win_ms=500.0, hop_ms=250.0)
    m = min(vr.size, mr.size)
    vr, mr = vr[:m], mr[:m]
    thr = max(_noise_floor_gate_db(vr, rel_drop_db=15.0, floor_margin_db=5.5), -50.0)
    act = (vr > thr).astype(np.float64)
    act_idx = np.flatnonzero(act > 0.5)
    total_s = vocal_st.shape[1] / float(sr)
    if act_idx.size == 0 or total_s <= dur_s * 2.1:
        s0 = max(0.0, (total_s - dur_s) * 0.5)
        return [{"id": "clip1", "label": "代表区間", "start_s": round(s0, 2), "end_s": round(min(total_s, s0 + dur_s), 2)}]

    first_s = float(act_idx[0]) * hop_s
    last_s = float(act_idx[-1] + 1) * hop_s
    sung_span_s = last_s - first_s
    win_f = max(4, round(dur_s / hop_s))

    # Chorus-only take (e.g. demon's shot ~36-40s sung span): split cleanly into 1st half and 2nd half of sung chorus
    if sung_span_s <= 48.0:
        c1 = max(0.0, first_s + 0.5)
        c2 = min(max(c1 + dur_s + 1.5, last_s - dur_s - 0.5), total_s - dur_s)
        return [
            {"id": "secA", "label": "前半フレーズ", "start_s": round(c1, 2), "end_s": round(c1 + dur_s, 2)},
            {"id": "secB", "label": "後半サビ（クライマックス）", "start_s": round(c2, 2), "end_s": round(c2 + dur_s, 2)},
        ]

    # Full-length song: pick energetic chorus window first, then pick a contrasting lower-energy verse window
    candidates: list[tuple[int, float, float]] = []
    for i in range(max(1, m - win_f)):
        af = float(np.mean(act[i : i + win_f]))
        if af < 0.58:
            continue
        me = float(np.percentile(mr[i : i + win_f], 75))
        candidates.append((i, af, me))
    if not candidates:
        for i in range(max(1, m - win_f)):
            af = float(np.mean(act[i : i + win_f]))
            if af >= 0.25:
                candidates.append((i, af, float(np.mean(mr[i : i + win_f]))))

    # Best chorus: high mix energy + high vocal density (preferring middle/later chorus)
    best_chorus = max(candidates, key=lambda r: r[2] + 6.0 * r[1] + (0.6 if (r[0] * hop_s) > 0.30 * total_s else 0.0))
    ch_s = round(best_chorus[0] * hop_s, 2)

    # Best verse: non-overlapping (at least dur_s + 6s away), high vocal density, lower backing loudness than chorus
    verse_cands = [r for r in candidates if abs(r[0] * hop_s - ch_s) >= dur_s + 6.0]
    if not verse_cands:
        verse_cands = [r for r in candidates if abs(r[0] * hop_s - ch_s) >= dur_s]
    if verse_cands:
        best_verse = max(verse_cands, key=lambda r: 8.0 * r[1] - 0.65 * r[2] + (1.2 if (r[0] * hop_s) < ch_s else 0.0))
        vs_s = round(best_verse[0] * hop_s, 2)
    else:
        vs_s = round(max(0.0, ch_s - dur_s - 4.0), 2)

    pair = [
        {"id": "secA", "label": "Aメロ／抑えめ区間", "start_s": vs_s, "end_s": round(vs_s + dur_s, 2)},
        {"id": "secB", "label": "サビ／高密度区間", "start_s": ch_s, "end_s": round(ch_s + dur_s, 2)},
    ]
    return pair


def build_console(base_dir: Path = DUAL_ROOT) -> Path:
    eval_dir = base_dir / "blind_eval"
    audio_dir = eval_dir / "audio"
    audio_dir.mkdir(parents=True, exist_ok=True)

    rng = secrets.SystemRandom()
    blind_key: dict[str, Any] = {"created_for": "v11.3 Opus vs Carbon full-track blind comparison", "songs": {}}
    public_manifest: list[dict[str, Any]] = []

    for s_idx, song in enumerate(SONGS, start=1):
        if not all((base_dir / r / song / "v11_report.json").is_file() for r in RECIPES):
            print(f"[skip] {song}: missing full-track render")
            continue

        renders: dict[str, dict[str, Any]] = {}
        for r in RECIPES:
            r_dir = base_dir / r / song
            rep = json.loads((r_dir / "v11_report.json").read_text(encoding="utf-8"))
            mix_p = next(r_dir.glob("*_v11_mix.wav"))
            vb_p = next(r_dir.glob("*_v11_vocal_bus.wav"))
            inst_p = r_dir / "s1_stems" / "Inst_Raw.wav"
            harm_list = list(r_dir.glob("*_v11_harmony_bus.wav"))
            mix_st, sr = _read_st(mix_p)
            vb_st, _ = _read_st(vb_p)
            inst_raw, _ = _read_st(inst_p)
            inst_g_db = float(next((x.get("inst_in_gain_db", 0.0) for x in rep.get("stage_log", []) if x.get("stage") == "gain_staging"), 0.0))
            inst_st = (inst_raw.astype(np.float64) * (10.0 ** (inst_g_db / 20.0))).astype(np.float32)
            n = min(mix_st.shape[1], vb_st.shape[1], inst_st.shape[1])
            harm_st = np.zeros((2, n), dtype=np.float32)
            if harm_list:
                h_tmp, _ = _read_st(harm_list[0])
                nh = min(n, h_tmp.shape[1])
                harm_st[:, :nh] = h_tmp[:, :nh]
            renders[r] = {
                "report": rep,
                "sr": sr,
                "n": n,
                "mix": mix_st[:, :n],
                "vb": vb_st[:, :n],
                "bg": (inst_st[:, :n].astype(np.float64) + harm_st.astype(np.float64)).astype(np.float32),
                "has_harm": bool(harm_list),
                "song_file": rep.get("song_path"),
            }

        sr = renders["opus_v11_3"]["sr"]
        n = min(renders["opus_v11_3"]["n"], renders["carbon_v11_3"]["n"])
        windows = _pick_two_sung_windows(renders["carbon_v11_3"]["vb"][:, :n], renders["carbon_v11_3"]["mix"][:, :n], sr)

        song_key_entry: dict[str, Any] = {"clips": {}, "full": {}, "telemetry": {}}
        for r in RECIPES:
            d_tel = renders[r]["report"].get("distance", {})
            song_key_entry["telemetry"][r] = {
                "k_vi_lu": d_tel.get("k_vi_lu"),
                "mid_margin_db": d_tel.get("mid_margin_db"),
                "chain_onset_gain_bb_db": d_tel.get("chain_onset_gain_bb_db"),
                "wet_ratio_active_db": d_tel.get("wet_ratio_active_db"),
                "song_path": renders[r]["song_file"],
            }

        clip_entries: list[dict[str, Any]] = []
        for c_idx, w in enumerate(windows, start=1):
            i0, i1 = round(w["start_s"] * sr), min(n, round(w["end_s"] * sr))
            order = list(RECIPES)
            if rng.choice([True, False]):
                order.reverse()
            map_xy = {"X": order[0], "Y": order[1]}
            song_key_entry["clips"][w["id"]] = {**w, "X": map_xy["X"], "Y": map_xy["Y"]}

            # Active vocal mask inside clip for exact vocal-level matching
            vm_ref = _to_mono(renders["carbon_v11_3"]["vb"][:, i0:i1]).astype(np.float64)
            kx_o = v8_dsp.k_weight(renders["opus_v11_3"]["vb"][:, i0:i1].astype(np.float64), sr)
            kx_c = v8_dsp.k_weight(renders["carbon_v11_3"]["vb"][:, i0:i1].astype(np.float64), sr)
            act_sm = (vm_ref**2) > (0.02 * float(np.percentile(vm_ref**2, 95)))
            if int(np.count_nonzero(act_sm)) < sr // 4:
                act_sm = np.ones(i1 - i0, dtype=bool)
            p_vo = float(np.sum(np.mean(kx_o[:, act_sm] ** 2, axis=1))) + 1e-12
            p_vc = float(np.sum(np.mean(kx_c[:, act_sm] ** 2, axis=1))) + 1e-12
            p_v_mid = np.sqrt(p_vo * p_vc)
            v_scales = {"opus_v11_3": float(np.sqrt(p_v_mid / p_vo)), "carbon_v11_3": float(np.sqrt(p_v_mid / p_vc))}

            files_xy: dict[str, dict[str, str]] = {}
            for side, r_name in map_xy.items():
                rd = renders[r_name]
                as_is = _fade_edges(_norm_lufs(rd["mix"][:, i0:i1], sr, TARGET_LUFS, mask=act_sm), sr)
                vm_mix = rd["bg"][:, i0:i1].astype(np.float64) + rd["vb"][:, i0:i1].astype(np.float64) * v_scales[r_name]
                v_matched = _fade_edges(_norm_lufs(vm_mix, sr, TARGET_LUFS, mask=act_sm), sr)

                f_asis = f"s{s_idx:02d}_c{c_idx}_{side}_asis.wav"
                f_vm = f"s{s_idx:02d}_c{c_idx}_{side}_vmatch.wav"
                sf.write(audio_dir / f_asis, as_is.T, sr, subtype="PCM_16")
                sf.write(audio_dir / f_vm, v_matched.T, sr, subtype="PCM_16")
                files_xy[side] = {"asis": f"audio/{f_asis}", "vmatch": f"audio/{f_vm}"}

            clip_entries.append({
                "clip_uid": f"s{s_idx:02d}_{w['id']}",
                "song": song,
                "section_label": w["label"],
                "time_range": f"{int(w['start_s'] // 60)}:{w['start_s'] % 60:04.1f} – {int(w['end_s'] // 60)}:{w['end_s'] % 60:04.1f}",
                "dur_s": round((i1 - i0) / float(sr), 2),
                "files": files_xy,
            })

        # Full-track blind streams + stems for blind 1-knob vocal trim on the chorus clip
        f_order = list(RECIPES)
        if rng.choice([True, False]):
            f_order.reverse()
        f_map = {"A": f_order[0], "B": f_order[1]}
        song_key_entry["full"] = f_map
        full_files: dict[str, dict[str, str]] = {}
        ch_w = windows[-1]
        ci0, ci1 = round(ch_w["start_s"] * sr), min(n, round(ch_w["end_s"] * sr))
        for side, r_name in f_map.items():
            rd = renders[r_name]
            vm_full = _to_mono(rd["vb"][:, :n]).astype(np.float64)
            act_full = (vm_full**2) > (0.02 * float(np.percentile(vm_full**2, 95)))
            full_norm = _norm_lufs(rd["mix"][:, :n], sr, TARGET_LUFS, mask=act_full)
            f_full = f"s{s_idx:02d}_full_{side}.wav"
            sf.write(audio_dir / f_full, full_norm.T, sr, subtype="PCM_16")

            # Stems on chorus excerpt normalized by the same gain factor so slider 0.0 = exact default balance!
            pre_sum = rd["bg"][:, ci0:ci1].astype(np.float64) + rd["vb"][:, ci0:ci1].astype(np.float64)
            kx_pre = v8_dsp.k_weight(pre_sum, sr)
            cur_l = float(v8_dsp.lufs_ungated(float(np.sum(np.mean(kx_pre**2, axis=1)))))
            g_stem = 10.0 ** ((TARGET_LUFS - cur_l) / 20.0) if np.isfinite(cur_l) else 1.0
            f_vb = f"s{s_idx:02d}_knob_{side}_vb.wav"
            f_bg = f"s{s_idx:02d}_knob_{side}_bg.wav"
            sf.write(audio_dir / f_vb, _fade_edges((rd["vb"][:, ci0:ci1] * g_stem).astype(np.float32), sr).T, sr, subtype="PCM_16")
            sf.write(audio_dir / f_bg, _fade_edges((rd["bg"][:, ci0:ci1] * g_stem).astype(np.float32), sr).T, sr, subtype="PCM_16")
            full_files[side] = {
                "full": f"audio/{f_full}",
                "knob_vb": f"audio/{f_vb}",
                "knob_bg": f"audio/{f_bg}",
            }

        blind_key["songs"][song] = song_key_entry
        public_manifest.append({
            "song_idx": s_idx,
            "song": song,
            "has_harm": renders["carbon_v11_3"]["has_harm"],
            "clips": clip_entries,
            "full_files": full_files,
        })

    (eval_dir / "blind_key.json").write_text(json.dumps(blind_key, ensure_ascii=False, indent=2), encoding="utf-8")
    (eval_dir / "manifest_public.json").write_text(json.dumps(public_manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    html_path = eval_dir / "index.html"
    html_path.write_text(_render_html(public_manifest), encoding="utf-8")
    print(f"Built blind console at {html_path} ({len(public_manifest)} songs)")
    return html_path


def _render_html(manifest: list[dict[str, Any]]) -> str:
    manifest_json = json.dumps(manifest, ensure_ascii=False)
    tpl = r"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>MIX Automation v11.3 — フル尺ブラインド対決コンソール</title>
<style>
  :root {
    --bg: #0f1218;
    --panel: #171c26;
    --panel2: #1f2634;
    --border: #2c3548;
    --text: #eef2f8;
    --muted: #9aa6bc;
    --accent: #4da3ff;
    --accent2: #3ddc97;
    --warn: #ffb454;
  }
  * { box-sizing: border-box; }
  body {
    margin: 0; padding: 24px 16px 80px;
    background: var(--bg); color: var(--text);
    font-family: "Segoe UI", "Hiragino Sans", "Meiryo", sans-serif;
    line-height: 1.55;
  }
  .wrap { max-width: 1020px; margin: 0 auto; }
  h1 { font-size: 1.45rem; margin: 0 0 6px; }
  .sub { color: var(--muted); font-size: 0.92rem; margin-bottom: 18px; }
  .topbar {
    display: flex; flex-wrap: wrap; gap: 10px; align-items: center; justify-content: space-between;
    background: var(--panel); border: 1px solid var(--border); border-radius: 10px;
    padding: 12px 16px; margin-bottom: 20px; position: sticky; top: 8px; z-index: 20;
  }
  .tabs, .mode-toggle { display: flex; gap: 6px; flex-wrap: wrap; }
  button {
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 7px 13px; font-size: 0.9rem; cursor: pointer;
    transition: background 0.12s, border-color 0.12s;
  }
  button:hover { border-color: var(--accent); }
  button.active { background: var(--accent); color: #08101c; border-color: var(--accent); font-weight: 600; }
  button.active-green { background: var(--accent2); color: #071910; border-color: var(--accent2); font-weight: 600; }
  button.flag-btn { border-color: var(--warn); color: var(--warn); }
  .card {
    background: var(--panel); border: 1px solid var(--border); border-radius: 12px;
    padding: 18px; margin-bottom: 18px;
  }
  .card-head { display: flex; justify-content: space-between; align-items: baseline; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .song-title { font-size: 1.12rem; font-weight: 700; }
  .badge { font-size: 0.8rem; padding: 2px 9px; border-radius: 99px; background: var(--panel2); color: var(--muted); border: 1px solid var(--border); }
  .transport { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; margin-bottom: 10px; }
  .xy-btn { min-width: 82px; font-size: 1rem; padding: 9px 18px; font-weight: 700; }
  .prog-wrap {
    width: 100%; height: 12px; background: #0b0d12; border: 1px solid var(--border);
    border-radius: 6px; overflow: hidden; cursor: pointer; margin: 8px 0 14px; position: relative;
  }
  .prog-bar { height: 100%; width: 0%; background: linear-gradient(90deg, var(--accent), var(--accent2)); pointer-events: none; }
  .q-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 12px; margin-bottom: 10px; }
  @media (max-width: 680px) { .q-grid { grid-template-columns: 1fr; } }
  .q-box { background: var(--panel2); border: 1px solid var(--border); border-radius: 8px; padding: 10px 12px; }
  .q-label { font-size: 0.85rem; color: var(--muted); margin-bottom: 6px; }
  .choice-row { display: flex; gap: 6px; flex-wrap: wrap; }
  .tag-btn { font-size: 0.82rem; padding: 5px 10px; }
  textarea {
    width: 100%; background: #0d1017; color: var(--text); border: 1px solid var(--border);
    border-radius: 7px; padding: 8px 10px; font-size: 0.88rem; margin-top: 8px; resize: vertical;
  }
  .status { font-size: 0.83rem; color: var(--muted); }
  .slider-row { display: flex; align-items: center; gap: 14px; margin: 12px 0; }
  input[type=range] { flex: 1; accent-color: var(--accent2); height: 6px; cursor: pointer; }
  .export-box { background: var(--panel); border: 1px solid var(--accent); border-radius: 12px; padding: 18px; margin-top: 24px; }
  .hidden { display: none; }
</style>
</head>
<body>
<div class="wrap">
  <h1>MIX Automation v11.3 — フル尺ブラインド対決（Opus 路線 vs Carbon 路線）</h1>
  <div class="sub">
    すべてのクリップは<strong>フル尺レンダリング音源</strong>から直接切り出されており、X / Y の割り当ては区間ごとに完全ランダム封印されています。再生中に X / Y を押すとクリックなしで即座に切り替わります。
  </div>

  <div class="topbar">
    <div class="tabs">
      <button id="tab-clips" class="active" onclick="switchTab('clips')">① 区間別ブラインド投票（Aメロ＆サビ）</button>
      <button id="tab-full" onclick="switchTab('full')">② フル尺通し聴き ＆ 声の奥行きつまみ</button>
    </div>
    <div class="mode-toggle" id="level-mode-bar">
      <span class="status" style="align-self:center;">音量基準:</span>
      <button id="mode-asis" class="active" onclick="setLevelMode('asis')">そのままの完成バランス (-14 LUFS)</button>
      <button id="mode-vmatch" onclick="setLevelMode('vmatch')">声の大きさ完全一致モード</button>
    </div>
  </div>

  <div id="err-banner" class="card hidden" style="border-color:#ff5c5c;color:#ffb3b3;"></div>

  <div id="view-clips"></div>
  <div id="view-full" class="hidden"></div>

  <div class="export-box">
    <div style="display:flex;justify-content:space-between;align-items:center;flex-wrap:wrap;gap:10px;">
      <strong>投票結果のコピー（このままチャットに貼り付けられます）</strong>
      <div style="display:flex;gap:8px;">
        <button id="copy-btn" class="active-green" onclick="copySummary()">結果をクリップボードにコピー</button>
        <button onclick="resetVotes()">入力をリセット</button>
      </div>
    </div>
    <textarea id="summary-out" rows="12" readonly></textarea>
  </div>
</div>

<script>
const MANIFEST = __MANIFEST_JSON__;
const STORAGE_KEY = "mix_auto_v11_3_dual_votes_v1";
const FIX_TAGS = [
  "そのままポン出しOK", "声を少し前へ", "声を少し奥へ",
  "アタックを穏やかに", "アタックをもう少し立てる",
  "低中域のボワつきを減らす", "息・休符ノイズを減らす",
  "空間をもう少し濡らす", "空間をもう少し乾かす", "ハモリバランス調整"
];

let votes = {};
try { votes = JSON.parse(localStorage.getItem(STORAGE_KEY) || "{}"); } catch (e) { votes = {}; }

let audioCtx = null;
let bufferCache = {};
let levelMode = "asis";
let activeState = { uid: null, kind: null, side: "X", startCtxTime: 0, offsetS: 0, durS: 0, playing: false, nodes: null, loop: true };

function ensureCtx() {
  if (!audioCtx) audioCtx = new (window.AudioContext || window.webkitAudioContext)();
  if (audioCtx.state === "suspended") audioCtx.resume();
  return audioCtx;
}

async function loadBuf(url) {
  if (bufferCache[url]) return bufferCache[url];
  const resp = await fetch(url);
  if (!resp.ok) throw new Error("HTTP " + resp.status + " loading " + url);
  const arr = await resp.arrayBuffer();
  const buf = await ensureCtx().decodeAudioData(arr);
  bufferCache[url] = buf;
  return buf;
}

function stopPlayback() {
  if (activeState.nodes) {
    for (const src of activeState.nodes.sources) {
      try { src.stop(); } catch (e) {}
    }
    activeState.nodes = null;
  }
  activeState.playing = false;
  updateTransportUI();
}

function findClip(uid) {
  for (const s of MANIFEST) {
    for (const c of s.clips) {
      if (c.clip_uid === uid) return c;
    }
  }
  return null;
}

async function playClip(uid, side, seekFrac) {
  try {
    const c = findClip(uid);
    if (!c) return;
    const ctx = ensureCtx();
    const statusEl = document.getElementById("st-" + uid);
    if (activeState.playing && activeState.uid === uid && activeState.kind === "clip" && seekFrac === undefined) {
      // Seamless clickless X/Y crossfade
      activeState.side = side;
      const now = ctx.currentTime;
      const gx = side === "X" ? 1.0 : 0.0;
      const gy = side === "Y" ? 1.0 : 0.0;
      activeState.nodes.gainX.gain.cancelScheduledValues(now);
      activeState.nodes.gainY.gain.cancelScheduledValues(now);
      activeState.nodes.gainX.gain.setTargetAtTime(gx, now, 0.006);
      activeState.nodes.gainY.gain.setTargetAtTime(gy, now, 0.006);
      updateTransportUI();
      return;
    }

    let curOffset = 0;
    if (seekFrac !== undefined) {
      curOffset = Math.max(0, Math.min(0.99, seekFrac)) * c.dur_s;
    } else if (activeState.uid === uid && activeState.offsetS > 0 && activeState.offsetS < c.dur_s) {
      curOffset = activeState.offsetS;
    }
    stopPlayback();
    if (statusEl) statusEl.textContent = "音源を読み込み中...";

    const urlX = c.files.X[levelMode];
    const urlY = c.files.Y[levelMode];
    const [bufX, bufY] = await Promise.all([loadBuf(urlX), loadBuf(urlY)]);
    const dur = Math.min(bufX.duration, bufY.duration);

    const srcX = ctx.createBufferSource();
    const srcY = ctx.createBufferSource();
    srcX.buffer = bufX; srcY.buffer = bufY;
    srcX.loop = true; srcY.loop = true;

    const gainX = ctx.createGain();
    const gainY = ctx.createGain();
    gainX.gain.value = side === "X" ? 1.0 : 0.0;
    gainY.gain.value = side === "Y" ? 1.0 : 0.0;
    srcX.connect(gainX).connect(ctx.destination);
    srcY.connect(gainY).connect(ctx.destination);

    const t0 = ctx.currentTime + 0.02;
    srcX.start(t0, curOffset);
    srcY.start(t0, curOffset);

    activeState = {
      uid: uid, kind: "clip", side: side, startCtxTime: t0 - curOffset,
      offsetS: curOffset, durS: dur, playing: true,
      nodes: { sources: [srcX, srcY], gainX: gainX, gainY: gainY }, loop: true
    };
    if (statusEl) statusEl.textContent = "再生中 (" + (levelMode === "asis" ? "完成バランス" : "声量一致") + ")";
    updateTransportUI();
  } catch (err) {
    const b = document.getElementById("err-banner");
    b.classList.remove("hidden");
    b.textContent = "再生エラー: " + err.message;
  }
}

async function playKnob(songIdx, side) {
  try {
    const s = MANIFEST.find(x => x.song_idx === songIdx);
    if (!s) return;
    const uid = "knob_" + songIdx;
    const ctx = ensureCtx();
    const stEl = document.getElementById("st-" + uid);
    const slider = document.getElementById("sl-" + uid + "-" + side);
    const dbOffset = parseFloat(slider ? slider.value : "0");

    if (activeState.playing && activeState.uid === uid && activeState.side === side) {
      stopPlayback();
      return;
    }
    stopPlayback();
    if (stEl) stEl.textContent = "ステムを読み込み中...";

    const f = s.full_files[side];
    const [bufVb, bufBg] = await Promise.all([loadBuf(f.knob_vb), loadBuf(f.knob_bg)]);
    const srcVb = ctx.createBufferSource();
    const srcBg = ctx.createBufferSource();
    srcVb.buffer = bufVb; srcBg.buffer = bufBg;
    srcVb.loop = true; srcBg.loop = true;

    const gainVb = ctx.createGain();
    gainVb.gain.value = Math.pow(10.0, dbOffset / 20.0);
    srcVb.connect(gainVb).connect(ctx.destination);
    srcBg.connect(ctx.destination);

    const t0 = ctx.currentTime + 0.02;
    srcVb.start(t0, 0); srcBg.start(t0, 0);
    activeState = {
      uid: uid, kind: "knob", side: side, startCtxTime: t0, offsetS: 0,
      durS: Math.min(bufVb.duration, bufBg.duration), playing: true,
      nodes: { sources: [srcVb, srcBg], gainVb: gainVb }, loop: true
    };
    if (stEl) stEl.textContent = "案 " + side + " をループ再生中（スライダーで声の奥行きを調整）";
    updateTransportUI();
  } catch (err) {
    const b = document.getElementById("err-banner");
    b.classList.remove("hidden");
    b.textContent = "再生エラー: " + err.message;
  }
}

function onKnobSlide(songIdx, side, valStr) {
  const uid = "knob_" + songIdx;
  const dbVal = parseFloat(valStr);
  if (activeState.playing && activeState.uid === uid && activeState.side === side && activeState.nodes && activeState.nodes.gainVb) {
    const now = ensureCtx().currentTime;
    activeState.nodes.gainVb.gain.setTargetAtTime(Math.pow(10.0, dbVal / 20.0), now, 0.015);
  }
  votes[uid] = votes[uid] || {};
  votes[uid]["trim_" + side] = Math.round(dbVal * 100) / 100;
  saveVotes();
}

function setLevelMode(m) {
  levelMode = m;
  document.getElementById("mode-asis").classList.toggle("active", m === "asis");
  document.getElementById("mode-vmatch").classList.toggle("active", m === "vmatch");
  if (activeState.playing && activeState.kind === "clip") {
    const curElapsed = (ensureCtx().currentTime - activeState.startCtxTime) % activeState.durS;
    const uid = activeState.uid;
    const side = activeState.side;
    const dur = activeState.durS;
    stopPlayback();
    playClip(uid, side, curElapsed / Math.max(dur, 0.1));
  }
}

function switchTab(t) {
  stopPlayback();
  document.getElementById("tab-clips").classList.toggle("active", t === "clips");
  document.getElementById("tab-full").classList.toggle("active", t === "full");
  document.getElementById("view-clips").classList.toggle("hidden", t !== "clips");
  document.getElementById("view-full").classList.toggle("hidden", t !== "full");
  document.getElementById("level-mode-bar").classList.toggle("hidden", t !== "clips");
}

function flagMoment(uid) {
  let sec = 0;
  if (activeState.playing && activeState.uid === uid && activeState.durS > 0) {
    sec = (ensureCtx().currentTime - activeState.startCtxTime) % activeState.durS;
  }
  const stamp = "[" + activeState.side + " @" + sec.toFixed(1) + "s] ";
  votes[uid] = votes[uid] || {};
  votes[uid].memo = (votes[uid].memo ? votes[uid].memo + " " : "") + stamp;
  const ta = document.getElementById("memo-" + uid);
  if (ta) { ta.value = votes[uid].memo; ta.focus(); }
  saveVotes();
}

function setChoice(uid, field, val) {
  votes[uid] = votes[uid] || {};
  votes[uid][field] = val;
  saveVotes();
  renderAllButtons(uid);
}

function toggleTag(uid, tag) {
  votes[uid] = votes[uid] || {};
  const cur = votes[uid].tags || [];
  const idx = cur.indexOf(tag);
  if (idx >= 0) cur.splice(idx, 1); else cur.push(tag);
  votes[uid].tags = cur;
  saveVotes();
  renderAllButtons(uid);
}

function setMemo(uid, text) {
  votes[uid] = votes[uid] || {};
  votes[uid].memo = text;
  saveVotes();
}

function saveVotes() {
  try { localStorage.setItem(STORAGE_KEY, JSON.stringify(votes)); } catch (e) {}
  updateSummaryText();
}

function renderAllButtons(uid) {
  const v = votes[uid] || {};
  for (const f of ["liked", "clearer"]) {
    for (const opt of ["X", "tie", "Y"]) {
      const btn = document.getElementById("btn-" + uid + "-" + f + "-" + opt);
      if (btn) btn.classList.toggle("active-green", v[f] === opt);
    }
  }
  const tags = v.tags || [];
  FIX_TAGS.forEach((tg, idx) => {
    const btn = document.getElementById("tag-" + uid + "-" + idx);
    if (btn) btn.classList.toggle("active", tags.indexOf(tg) >= 0);
  });
}

function updateTransportUI() {
  for (const s of MANIFEST) {
    for (const c of s.clips) {
      const uid = c.clip_uid;
      const on = activeState.playing && activeState.uid === uid;
      const bx = document.getElementById("play-" + uid + "-X");
      const by = document.getElementById("play-" + uid + "-Y");
      if (bx) bx.classList.toggle("active", on && activeState.side === "X");
      if (by) by.classList.toggle("active", on && activeState.side === "Y");
      if (!on) {
        const st = document.getElementById("st-" + uid);
        if (st && st.textContent.indexOf("再生中") === 0) st.textContent = "待機中";
      }
    }
  }
}

function buildUI() {
  const vc = document.getElementById("view-clips");
  const vf = document.getElementById("view-full");
  let htmlClips = "";
  let htmlFull = "";

  for (const s of MANIFEST) {
    const harmBadge = s.has_harm ? '<span class="badge">ハモリトラックあり</span>' : '<span class="badge">リード＋オケ</span>';
    for (const c of s.clips) {
      const uid = c.clip_uid;
      const v = votes[uid] || {};
      let tagsHtml = "";
      FIX_TAGS.forEach((tg, idx) => {
        tagsHtml += '<button id="tag-' + uid + '-' + idx + '" class="tag-btn" onclick="toggleTag(\'' + uid + '\',\'' + tg + '\')">' + tg + '</button>';
      });
      htmlClips += '<div class="card">' +
        '<div class="card-head">' +
          '<div><span class="song-title">' + s.song + '</span> — <span>' + c.section_label + '</span></div>' +
          '<div>' + harmBadge + ' <span class="badge">' + c.time_range + '</span></div>' +
        '</div>' +
        '<div class="transport">' +
          '<button id="play-' + uid + '-X" class="xy-btn" onclick="playClip(\'' + uid + '\',\'X\')">▶ X</button>' +
          '<button id="play-' + uid + '-Y" class="xy-btn" onclick="playClip(\'' + uid + '\',\'Y\')">▶ Y</button>' +
          '<button onclick="stopPlayback()">■ 停止</button>' +
          '<button class="flag-btn" onclick="flagMoment(\'' + uid + '\')">⚑ 気になった瞬間を記録</button>' +
          '<span class="status" id="st-' + uid + '">待機中</span>' +
        '</div>' +
        '<div class="prog-wrap" onclick="onSeekClick(event,\'' + uid + '\')"><div class="prog-bar" id="prog-' + uid + '"></div></div>' +
        '<div class="q-grid">' +
          '<div class="q-box"><div class="q-label">Q1. 総合で好きなのは？</div><div class="choice-row">' +
            '<button id="btn-' + uid + '-liked-X" onclick="setChoice(\'' + uid + '\',\'liked\',\'X\')">X が好き</button>' +
            '<button id="btn-' + uid + '-liked-tie" onclick="setChoice(\'' + uid + '\',\'liked\',\'tie\')">同じ／迷う</button>' +
            '<button id="btn-' + uid + '-liked-Y" onclick="setChoice(\'' + uid + '\',\'liked\',\'Y\')">Y が好き</button>' +
          '</div></div>' +
          '<div class="q-box"><div class="q-label">Q2. 歌詞が聞き取りやすいのは？</div><div class="choice-row">' +
            '<button id="btn-' + uid + '-clearer-X" onclick="setChoice(\'' + uid + '\',\'clearer\',\'X\')">X が明瞭</button>' +
            '<button id="btn-' + uid + '-clearer-tie" onclick="setChoice(\'' + uid + '\',\'clearer\',\'tie\')">同じ</button>' +
            '<button id="btn-' + uid + '-clearer-Y" onclick="setChoice(\'' + uid + '\',\'clearer\',\'Y\')">Y が明瞭</button>' +
          '</div></div>' +
        '</div>' +
        '<div class="q-box"><div class="q-label">Q3. 好きな方をあと少し直すなら？（複数可）</div><div class="choice-row">' + tagsHtml + '</div></div>' +
        '<textarea id="memo-' + uid + '" rows="2" placeholder="自由メモ（気になった歌詞・帯域・ハモリ・空間など）" oninput="setMemo(\'' + uid + '\',this.value)">' + (v.memo || "") + '</textarea>' +
      '</div>';
    }

    const kuid = "knob_" + s.song_idx;
    const kv = votes[kuid] || {};
    htmlFull += '<div class="card">' +
      '<div class="card-head"><span class="song-title">' + s.song + ' — フル尺通し聴き ＆ ブラインド声量つまみ</span>' + harmBadge + '</div>' +
      '<div style="display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:14px;">' +
        '<div class="q-box"><div class="q-label">フル尺ミックス A (-14 LUFS)</div><audio controls preload="none" style="width:100%" src="' + s.full_files.A.full + '"></audio></div>' +
        '<div class="q-box"><div class="q-label">フル尺ミックス B (-14 LUFS)</div><audio controls preload="none" style="width:100%" src="' + s.full_files.B.full + '"></audio></div>' +
      '</div>' +
      '<div class="q-box">' +
        '<div class="q-label">数字を見せない 1 本つまみ（サビ区間ループ：ちょうど浮く手前の気持ちいい奥行きに合わせる・中央が初期値）</div>' +
        '<div class="slider-row">' +
          '<button onclick="playKnob(' + s.song_idx + ',\'A\')">▶ 案 A で調整</button>' +
          '<input id="sl-' + kuid + '-A" type="range" min="-4.0" max="4.0" step="0.1" value="' + (kv.trim_A || 0) + '" oninput="onKnobSlide(' + s.song_idx + ',\'A\',this.value)">' +
        '</div>' +
        '<div class="slider-row">' +
          '<button onclick="playKnob(' + s.song_idx + ',\'B\')">▶ 案 B で調整</button>' +
          '<input id="sl-' + kuid + '-B" type="range" min="-4.0" max="4.0" step="0.1" value="' + (kv.trim_B || 0) + '" oninput="onKnobSlide(' + s.song_idx + ',\'B\',this.value)">' +
        '</div>' +
        '<div style="display:flex;justify-content:space-between;align-items:center;">' +
          '<span class="status" id="st-' + kuid + '">待機中</span>' +
          '<button onclick="stopPlayback()">■ 停止</button>' +
        '</div>' +
      '</div>' +
    '</div>';
  }

  vc.innerHTML = htmlClips;
  vf.innerHTML = htmlFull;
  for (const s of MANIFEST) {
    for (const c of s.clips) renderAllButtons(c.clip_uid);
  }
  updateSummaryText();
}

function onSeekClick(ev, uid) {
  const rect = ev.currentTarget.getBoundingClientRect();
  const frac = (ev.clientX - rect.left) / Math.max(rect.width, 1);
  const side = (activeState.uid === uid && activeState.side) ? activeState.side : "X";
  playClip(uid, side, frac);
}

function updateSummaryText() {
  const lines = ["## v11.3 フル尺ブラインド試聴結果"];
  for (const s of MANIFEST) {
    for (const c of s.clips) {
      const v = votes[c.clip_uid] || {};
      const lk = v.liked || "未回答";
      const cl = v.clearer || "未回答";
      const tg = (v.tags && v.tags.length) ? v.tags.join("・") : "-";
      const mm = v.memo ? " / メモ: " + v.memo : "";
      lines.push("- " + s.song + " [" + c.section_label + "]: 好き=" + lk + " / 明瞭=" + cl + " / 微調整=" + tg + mm);
    }
    const kv = votes["knob_" + s.song_idx];
    if (kv && (kv.trim_A !== undefined || kv.trim_B !== undefined)) {
      lines.push("  - つまみ微調整 (" + s.song + "): A=" + (kv.trim_A ?? 0) + " dB, B=" + (kv.trim_B ?? 0) + " dB");
    }
  }
  document.getElementById("summary-out").value = lines.join("\n");
}

function copySummary() {
  const ta = document.getElementById("summary-out");
  ta.select();
  const btn = document.getElementById("copy-btn");
  if (navigator.clipboard && navigator.clipboard.writeText) {
    navigator.clipboard.writeText(ta.value).then(() => {
      if (btn) { btn.textContent = "コピーしました！"; setTimeout(() => { btn.textContent = "結果をクリップボードにコピー"; }, 1800); }
    });
  } else {
    document.execCommand("copy");
    if (btn) { btn.textContent = "コピーしました！"; setTimeout(() => { btn.textContent = "結果をクリップボードにコピー"; }, 1800); }
  }
}

function resetVotes() {
  if (!confirm("入力した投票をリセットしますか？")) return;
  votes = {};
  localStorage.removeItem(STORAGE_KEY);
  buildUI();
}

setInterval(() => {
  if (activeState.playing && activeState.kind === "clip" && activeState.durS > 0 && audioCtx) {
    const el = (audioCtx.currentTime - activeState.startCtxTime) % activeState.durS;
    const bar = document.getElementById("prog-" + activeState.uid);
    if (bar) bar.style.width = Math.min(100, Math.max(0, (el / activeState.durS) * 100)).toFixed(1) + "%";
  }
}, 50);

buildUI();
</script>
</body>
</html>
"""
    return tpl.replace("__MANIFEST_JSON__", manifest_json)


if __name__ == "__main__":
    build_console()
