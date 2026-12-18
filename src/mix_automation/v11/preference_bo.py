"""Human-in-the-loop Preferential Bayesian Optimization (Laplace Pairwise GP) & Blind A/B Console.

Mathematically aligned with BoTorch PairwiseGP / Bradley-Terry preference learning:
- Learns a smooth latent preference utility f(x) over the 8-dimensional V11MacroIntent space [0, 1]^8
  purely from human blind A/B listening comparisons ("A is better" / "B is better" / "tie").
- Updates learnable DistanceCueWeights from winner/loser telemetry and user reason tags.
- Generates a self-contained synchronized HTML5 blind A/B listening console (-14.0 LUFS).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from mix_automation.v11.analyzer import diagnose_song
from mix_automation.v11.engine import (
    DEFAULT_PREF_PATH,
    PluginPool,
    load_song_audio_pair,
    load_user_preferences,
    run_v11_song,
    select_representative_slice,
    song_context_features,
)
from mix_automation.v11.models import (
    MACRO_AXES,
    DistanceCueWeights,
    V11MacroIntent,
)


@dataclass
class ComparisonRecord:
    round_idx: int
    cand_a: dict[str, float]
    cand_b: dict[str, float]
    winner: str                   # "A" | "B" | "tie"
    reasons: list[str]
    memo: str
    telemetry_a: dict[str, Any]
    telemetry_b: dict[str, Any]
    timestamp: str


class PairwiseGP:
    """Laplace-approximated Bradley-Terry Gaussian Process over [0, 1]^d pairwise preferences."""

    def __init__(
        self,
        *,
        lengthscale: float = 0.45,
        signal_var: float = 1.5,
        noise_scale: float = 0.35,
        jitter: float = 1e-5,
    ) -> None:
        self.lengthscale = float(lengthscale)
        self.signal_var = float(signal_var)
        self.noise_scale = float(noise_scale)
        self.jitter = float(jitter)
        self._X: np.ndarray = np.empty((0, len(MACRO_AXES)), dtype=np.float64)
        self._f_map: np.ndarray = np.empty((0,), dtype=np.float64)
        self._K_inv: np.ndarray = np.empty((0, 0), dtype=np.float64)
        self._post_cov: np.ndarray = np.empty((0, 0), dtype=np.float64)

    def _kernel(self, A: np.ndarray, B: np.ndarray) -> np.ndarray:
        """Matérn-5/2 ARD-isotropic kernel on [0, 1]^d."""
        diff = A[:, None, :] - B[None, :, :]
        r = np.sqrt(np.sum(diff**2, axis=-1)) / max(self.lengthscale, 1e-4)
        s5 = np.sqrt(5.0) * r
        return self.signal_var * (1.0 + s5 + (5.0 / 3.0) * (r**2)) * np.exp(-s5)

    def fit(self, X: np.ndarray, comparisons: list[tuple[int, int, float]]) -> None:
        """Fit latent utility f_map and Laplace posterior covariance given (idx_win, idx_lose, weight)."""
        X = np.asarray(X, dtype=np.float64)
        n = X.shape[0]
        self._X = X
        if n == 0:
            return
        K = self._kernel(X, X) + self.jitter * np.eye(n)
        K_inv = np.linalg.inv(K)
        self._K_inv = K_inv

        if not comparisons:
            self._f_map = np.zeros(n, dtype=np.float64)
            self._post_cov = K
            return

        inv_s = 1.0 / max(self.noise_scale, 1e-3)

        def neg_log_post(f: np.ndarray) -> tuple[float, np.ndarray]:
            val = 0.5 * float(f @ (K_inv @ f))
            grad = K_inv @ f
            for i_w, i_l, w in comparisons:
                z = (f[i_w] - f[i_l]) * inv_s
                # Stable log(1 + exp(-z))
                nll = float(np.logaddexp(0.0, -z))
                val += w * nll
                p_err = float(expit(-z))  # 1 - sigmoid(z)
                g_step = w * p_err * inv_s
                grad[i_w] -= g_step
                grad[i_l] += g_step
            return val, grad

        res = minimize(
            lambda f: neg_log_post(f)[0],
            np.zeros(n, dtype=np.float64),
            jac=lambda f: neg_log_post(f)[1],
            method="BFGS",
        )
        f_map = res.x
        self._f_map = f_map

        # Laplace Hessian W of negative log-likelihood at f_map
        W = np.zeros((n, n), dtype=np.float64)
        for i_w, i_l, w in comparisons:
            z = (f_map[i_w] - f_map[i_l]) * inv_s
            p = float(expit(z))
            c = w * p * (1.0 - p) * (inv_s**2)
            W[i_w, i_w] += c
            W[i_l, i_l] += c
            W[i_w, i_l] -= c
            W[i_l, i_w] -= c
        self._post_cov = np.linalg.inv(K_inv + W + self.jitter * np.eye(n))

    def predict(self, X_new: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Return posterior mean and standard deviation at query points X_new."""
        Xq = np.asarray(X_new, dtype=np.float64)
        if self._X.shape[0] == 0:
            return np.zeros(Xq.shape[0]), np.full(Xq.shape[0], np.sqrt(self.signal_var))
        k_s = self._kernel(Xq, self._X)
        alpha = self._K_inv @ self._f_map
        mean = k_s @ alpha
        # Predictive variance: k(x,x) - k_s K^-1 k_s^T + k_s K^-1 PostCov K^-1 k_s^T
        A = k_s @ self._K_inv
        var_prior_drop = np.sum(A * k_s, axis=1)
        var_post_term = np.sum((A @ self._post_cov) * A, axis=1)
        var = np.maximum(self.signal_var - var_prior_drop + var_post_term, 1e-6)
        return mean, np.sqrt(var)


def _build_gp_from_history(records: list[ComparisonRecord]) -> tuple[PairwiseGP, np.ndarray, list[tuple[int, int, float]]]:
    """Assemble unique candidate matrix and pairwise comparison list from session records."""
    pts: list[np.ndarray] = []
    comps: list[tuple[int, int, float]] = []

    def _add_pt(d: dict[str, float]) -> int:
        v = V11MacroIntent.from_dict(d).to_vector()
        for idx, existing in enumerate(pts):
            if float(np.linalg.norm(existing - v)) < 1e-4:
                return idx
        pts.append(v)
        return len(pts) - 1

    for r in records:
        ia = _add_pt(r.cand_a)
        ib = _add_pt(r.cand_b)
        if r.winner == "A":
            comps.append((ia, ib, 1.0))
        elif r.winner == "B":
            comps.append((ib, ia, 1.0))
        elif r.winner == "tie":
            # Soft symmetric tie evidence
            comps.append((ia, ib, 0.35))
            comps.append((ib, ia, 0.35))

    X = np.vstack(pts) if pts else np.empty((0, len(MACRO_AXES)), dtype=np.float64)
    gp = PairwiseGP()
    gp.fit(X, comps)
    return gp, X, comps


def propose_next_pair(
    records: list[ComparisonRecord],
    *,
    prior_intent: V11MacroIntent | None = None,
    seed: int = 42,
) -> tuple[V11MacroIntent, V11MacroIntent]:
    """Propose the next high-information blind A/B pair (champion vs challenger)."""
    rng = np.random.default_rng(seed + len(records) * 17)
    base = prior_intent or V11MacroIntent()

    # Round 1:
    # - If prior_intent is already learned (non-neutral from previous songs), pit the learned
    #   cross-song preference directly against the neutral 0.0 baseline (true blind generalization test!).
    # - If starting fresh (neutral prior), pit neutral baseline against deeper + tighter compression.
    if len(records) == 0:
        neutral = V11MacroIntent()
        cand_a = base
        if float(np.linalg.norm(base.to_vector() - neutral.to_vector())) >= 0.25:
            cand_b = neutral
        else:
            cand_b = V11MacroIntent(
                depth_offset_db=float(np.clip(base.depth_offset_db - 1.0, -2.5, 2.0)),
                compression_tightness=float(np.clip(base.compression_tightness + 0.55, -1.0, 1.0)),
                tonal_warmth=float(np.clip(base.tonal_warmth + 0.35, -1.0, 1.0)),
                presence_clarity=base.presence_clarity,
                saturation_drive=base.saturation_drive,
                space_amount=float(np.clip(base.space_amount - 0.15, -1.0, 1.0)),
                space_brightness=float(np.clip(base.space_brightness - 0.20, -1.0, 1.0)),
                distance_lock_strength=float(np.clip(base.distance_lock_strength + 0.15, 0.0, 1.0)),
            )
        return cand_a, cand_b

    gp, X, _comps = _build_gp_from_history(records)
    # Champion = highest posterior MAP utility among evaluated candidates
    means, _stds = gp.predict(X)
    best_idx = int(np.argmax(means))
    x_best = X[best_idx]
    champ = V11MacroIntent.from_vector(x_best)

    # Generate 1500 Sobol-like / mixed local+global challenger proposals in [0, 1]^8
    n_local = 900
    n_global = 600
    local_pts = np.clip(x_best[None, :] + rng.normal(0.0, 0.22, size=(n_local, len(MACRO_AXES))), 0.0, 1.0)
    global_pts = rng.uniform(0.0, 1.0, size=(n_global, len(MACRO_AXES)))
    pool = np.vstack([local_pts, global_pts])

    # Filter out candidates too close to the champion so every round has a clearly audible contrast
    min_dist = 0.36 if len(records) < 4 else 0.26
    dists = np.linalg.norm(pool - x_best[None, :], axis=1)
    valid = dists >= min_dist
    pool = pool[valid] if np.any(valid) else pool

    # Acquisition: UCB + uncertainty bonus (maximizes Expected Utility of Best Option)
    mu, sd = gp.predict(pool)
    beta = 1.6 if len(records) < 8 else 1.0
    acq = mu + beta * sd
    challenger_vec = pool[int(np.argmax(acq))]
    challenger = V11MacroIntent.from_vector(challenger_vec)
    return champ, challenger


def estimate_best_intent(records: list[ComparisonRecord], prior_intent: V11MacroIntent | None = None) -> V11MacroIntent:
    """Return posterior MAP optimal V11MacroIntent from all recorded comparisons."""
    if not records:
        return prior_intent or V11MacroIntent()
    gp, X, _comps = _build_gp_from_history(records)
    rng = np.random.default_rng(101)
    # Search both evaluated points and local neighborhood for smooth MAP optimum
    means_x, _ = gp.predict(X)
    x_top = X[int(np.argmax(means_x))]
    probes = np.vstack([
        X,
        np.clip(x_top[None, :] + rng.normal(0.0, 0.10, size=(600, len(MACRO_AXES))), 0.0, 1.0),
    ])
    m_all, _ = gp.predict(probes)
    return V11MacroIntent.from_vector(probes[int(np.argmax(m_all))])


def update_distance_cue_weights(
    weights: DistanceCueWeights,
    winner_tel: dict[str, Any],
    loser_tel: dict[str, Any],
    reasons: list[str],
    *,
    lr: float = 0.14,
) -> DistanceCueWeights:
    """Adapt the 4 auditory distance cue weights using the user's choice & reason tags."""
    w = weights.normalized()
    vec = np.asarray([w.mid_margin, w.hf_forward, w.micro_instability, w.spatial_dryness], dtype=np.float64)

    # Map human Japanese/English reason tags directly to the 4 cues
    tag_text = " ".join(reasons).lower()
    tag_boost = np.zeros(4, dtype=np.float64)
    if any(k in tag_text for k in ("距離", "奥行き", "音量", "バランス", "distance", "depth", "level")):
        tag_boost[0] += 0.35
    if any(k in tag_text for k in ("シャリ", "高域", "刺さ", "歯擦", "暖", "harsh", "bright", "sibil", "warm")):
        tag_boost[1] += 0.45
    if any(k in tag_text for k in ("コンプ", "張り付", "密度", "安定", "comp", "tight", "punch", "glue")):
        tag_boost[2] += 0.45
    if any(k in tag_text for k in ("空間", "リバーブ", "広が", "濡れ", "space", "reverb", "room", "wet")):
        tag_boost[3] += 0.45

    # Also reinforce cues where winner actually beat loser in measured telemetry
    if winner_tel and loser_tel:
        # Cue 1 (mid_margin closer to 0)
        if abs(float(winner_tel.get("mid_margin_db", 0.0))) < abs(float(loser_tel.get("mid_margin_db", 0.0))):
            tag_boost[0] += 0.15
        # Cue 2 (lower hf_forward excess)
        if float(winner_tel.get("hf_forward_db", 0.0)) < float(loser_tel.get("hf_forward_db", 0.0)):
            tag_boost[1] += 0.15
        # Cue 3 (lower micro_instability)
        if float(winner_tel.get("micro_instability_db", 6.0)) < float(loser_tel.get("micro_instability_db", 6.0)):
            tag_boost[2] += 0.15
        # Cue 4 (spatial dryness closer to 0)
        if abs(float(winner_tel.get("spatial_dryness_db", 0.0))) < abs(float(loser_tel.get("spatial_dryness_db", 0.0))):
            tag_boost[3] += 0.15

    vec = vec * np.exp(lr * tag_boost)
    vec = vec / float(np.sum(vec))
    return DistanceCueWeights(
        mid_margin=float(vec[0]),
        hf_forward=float(vec[1]),
        micro_instability=float(vec[2]),
        spatial_dryness=float(vec[3]),
    ).normalized()


def _write_ab_console_html(
    session_dir: Path,
    song_name: str,
    round_idx: int,
    wav_x_rel: str,
    wav_y_rel: str,
    slice_start_s: float,
    slice_end_s: float,
) -> Path:
    """Write a self-contained synchronized blind X/Y HTML5 listening console (-14 LUFS)."""
    html = f"""<!doctype html>
<html lang="ja">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width, initial-scale=1" />
<title>v11 Blind A/B Console — {song_name} (Round {round_idx})</title>
<style>
  :root {{ --bg:#121418; --card:#1b1f27; --ink:#eef1f6; --muted:#9aa4b5; --acc:#4ea8ff; --acc2:#38d39f; --line:#2c3340; }}
  body {{ margin:0; padding:24px; background:var(--bg); color:var(--ink); font-family:"Segoe UI","Yu Gothic UI",sans-serif; line-height:1.6; }}
  .wrap {{ max-width:860px; margin:0 auto; }}
  .card {{ background:var(--card); border:1px solid var(--line); border-radius:12px; padding:20px 24px; margin-bottom:18px; }}
  h1 {{ font-size:1.3rem; margin:0 0 6px; }}
  .sub {{ color:var(--muted); font-size:0.9rem; }}
  .controls {{ display:flex; gap:12px; flex-wrap:wrap; align-items:center; margin:16px 0; }}
  button {{ cursor:pointer; border:1px solid var(--line); background:#252b36; color:var(--ink); padding:10px 18px; border-radius:8px; font-size:0.95rem; font-weight:600; }}
  button.active-x {{ background:var(--acc); color:#09131f; border-color:var(--acc); }}
  button.active-y {{ background:var(--acc2); color:#061a13; border-color:var(--acc2); }}
  input[type=range] {{ width:100%; accent-color:var(--acc); }}
  .tags {{ display:flex; flex-wrap:wrap; gap:8px; margin:12px 0; }}
  .tags label {{ background:#232833; border:1px solid var(--line); border-radius:999px; padding:5px 12px; font-size:0.86rem; cursor:pointer; user-select:none; }}
  textarea {{ width:100%; box-sizing:border-box; background:#12151b; color:var(--ink); border:1px solid var(--line); border-radius:8px; padding:10px; font-family:inherit; }}
  pre {{ background:#0d1015; border:1px solid var(--line); border-radius:8px; padding:12px; overflow-x:auto; color:#9ce5ff; font-size:0.86rem; }}
  .hint {{ font-size:0.84rem; color:var(--muted); }}
</style>
</head>
<body>
<div class="wrap">
  <div class="card">
    <h1>MIX Automation v11 — ブラインド試聴コンソール（Round {round_idx}）</h1>
    <div class="sub">曲名: <b>{song_name}</b> ｜ 区間: {slice_start_s:.1f}s – {slice_end_s:.1f}s ｜ ラウドネス完全一致 (-14.0 LUFS)</div>
    <p class="hint">※ X と Y は毎回ランダムに割り当てられています。再生位置を保ったまま <b>[1]</b> / <b>[2]</b> キーまたはボタンで瞬時切替できます（<b>[Space]</b> で再生/停止）。</p>
    <div class="controls">
      <button id="btnPlay">▶ 再生 / 停止 (Space)</button>
      <button id="btnX" class="active-x">候補 X を聴く (1)</button>
      <button id="btnY">候補 Y を聴く (2)</button>
      <span id="timeLbl" class="sub">0.0s / 0.0s</span>
    </div>
    <input id="seek" type="range" min="0" max="100" step="0.1" value="0" />
    <audio id="audX" src="{wav_x_rel}" preload="auto"></audio>
    <audio id="audY" src="{wav_y_rel}" preload="auto"></audio>
  </div>

  <div class="card">
    <h2 style="font-size:1.05rem;margin-top:0;">あなたの耳の判定を記録</h2>
    <div class="controls">
      <button type="button" onclick="pick('X')" id="pickX">X の方が良い</button>
      <button type="button" onclick="pick('Y')" id="pickY">Y の方が良い</button>
      <button type="button" onclick="pick('tie')" id="pickTie">ほぼ同じ / 引き分け</button>
    </div>
    <div class="sub">選んだ理由（複数選択可・距離感モデルの重み学習に使われます）:</div>
    <div class="tags" id="tagBox">
      <label><input type="checkbox" value="距離感が自然で一定" onchange="updateCmd()"> 距離感が自然で一定</label>
      <label><input type="checkbox" value="コンプの張り付き・密度が良い" onchange="updateCmd()"> コンプの張り付き・密度が良い</label>
      <label><input type="checkbox" value="高域が刺さらず暖かい" onchange="updateCmd()"> 高域が刺さらず暖かい</label>
      <label><input type="checkbox" value="歌詞が奥でも聞き取りやすい" onchange="updateCmd()"> 歌詞が奥でも聞き取りやすい</label>
      <label><input type="checkbox" value="空間の馴染み・広がりが自然" onchange="updateCmd()"> 空間の馴染み・広がりが自然</label>
      <label><input type="checkbox" value="サチュレーション/質感が合う" onchange="updateCmd()"> サチュレーション/質感が合う</label>
    </div>
    <textarea id="memo" rows="2" placeholder="自由メモ（例：Xの方がサビで声の距離がブレない、Yは少し高域が硬い等）" oninput="updateCmd()"></textarea>
    <p class="sub" style="margin-top:14px;">下のコマンドを実行（または結果をチャットに貼付）すると選好 GP を更新して次のラウンドを生成します:</p>
    <pre id="cmdOut">判定ボタン（X / Y / 引き分け）を選んでください</pre>
  </div>
</div>
<script>
const audX = document.getElementById('audX');
const audY = document.getElementById('audY');
const seek = document.getElementById('seek');
const timeLbl = document.getElementById('timeLbl');
let active = 'X';
let playing = false;
let chosen = '';

function syncVolumes() {{
  audX.muted = (active !== 'X');
  audY.muted = (active !== 'Y');
  document.getElementById('btnX').className = active === 'X' ? 'active-x' : '';
  document.getElementById('btnY').className = active === 'Y' ? 'active-y' : '';
}}

function switchTo(ch) {{
  active = ch;
  const ref = (ch === 'X') ? audY : audX;
  const tgt = (ch === 'X') ? audX : audY;
  if (Math.abs(tgt.currentTime - ref.currentTime) > 0.04) {{
    tgt.currentTime = ref.currentTime;
  }}
  syncVolumes();
}}

async function togglePlay() {{
  if (!playing) {{
    audY.currentTime = audX.currentTime;
    syncVolumes();
    await Promise.all([audX.play(), audY.play()]);
    playing = true;
  }} else {{
    audX.pause(); audY.pause();
    playing = false;
  }}
}}

document.getElementById('btnPlay').onclick = togglePlay;
document.getElementById('btnX').onclick = () => switchTo('X');
document.getElementById('btnY').onclick = () => switchTo('Y');
seek.oninput = () => {{
  const t = parseFloat(seek.value);
  audX.currentTime = t; audY.currentTime = t;
}};
audX.ontimeupdate = () => {{
  if (audX.duration) {{
    seek.max = audX.duration;
    seek.value = audX.currentTime;
    timeLbl.textContent = audX.currentTime.toFixed(1) + 's / ' + audX.duration.toFixed(1) + 's';
  }}
}};
audX.onended = () => {{ playing = false; audX.currentTime = 0; audY.currentTime = 0; }};

document.addEventListener('keydown', (e) => {{
  if (e.target.tagName === 'TEXTAREA') return;
  if (e.code === 'Space') {{ e.preventDefault(); togglePlay(); }}
  if (e.key === '1') switchTo('X');
  if (e.key === '2') switchTo('Y');
}});

function pick(val) {{
  chosen = val;
  document.getElementById('pickX').className = val === 'X' ? 'active-x' : '';
  document.getElementById('pickY').className = val === 'Y' ? 'active-y' : '';
  document.getElementById('pickTie').className = val === 'tie' ? 'active-x' : '';
  updateCmd();
}}

function updateCmd() {{
  if (!chosen) return;
  const reasons = [...document.querySelectorAll('#tagBox input:checked')].map(i => i.value).join(',');
  const memo = document.getElementById('memo').value.replace(/"/g, "'");
  const sessDir = {json.dumps(str(session_dir.resolve()))};
  const rPart = reasons ? ` --reasons "${{reasons}}"` : '';
  const mPart = memo ? ` --memo "${{memo}}"` : '';
  document.getElementById('cmdOut').textContent =
    `mix-auto v11-ab-record "${{sessDir}}" --winner ${{chosen}}${{rPart}}${{mPart}} --next`;
}}
syncVolumes();
</script>
</body>
</html>
"""
    html_path = session_dir / f"round_{round_idx:02d}_blind_ab.html"
    html_path.write_text(html, encoding="utf-8")
    return html_path


def start_or_advance_ab_round(
    song_dir: Path,
    session_dir: Path,
    *,
    slice_dur_s: float = 36.0,
    slice_start_s: float | None = None,
    pool: PluginPool | None = None,
) -> dict[str, Any]:
    """Generate the next blind A/B pair (real VST3 plugins, -14 LUFS) and interactive HTML console."""
    session_dir.mkdir(parents=True, exist_ok=True)
    state_path = session_dir / "session_state.json"
    pre_diag = None
    if state_path.exists():
        state = json.loads(state_path.read_text(encoding="utf-8"))
        lead_full, inst_full, sr, song_name = load_song_audio_pair(Path(state["song_dir"]))
        saved_bpm = float(state.get("diagnosis", {}).get("tempo_bpm", 0.0)) or None
        pre_diag = diagnose_song(lead_full, inst_full, sr, song_name=song_name, tempo_bpm=saved_bpm)
    else:
        lead_full, inst_full, sr, song_name = load_song_audio_pair(song_dir)
        pre_diag = diagnose_song(lead_full, inst_full, sr, song_name=song_name)
        if slice_start_s is None:
            s0, s1 = select_representative_slice(lead_full, inst_full, sr, slice_dur_s=slice_dur_s)
        else:
            s0 = max(0.0, float(slice_start_s))
            s1 = min(lead_full.size / float(sr), s0 + float(slice_dur_s))
        state = {
            "song_dir": str(song_dir.resolve()),
            "song_name": song_name,
            "slice_start_s": s0,
            "slice_end_s": s1,
            "diagnosis": pre_diag.to_dict(),
            "history": [],
            "pending_round": None,
        }

    records = [ComparisonRecord(**h) for h in state["history"]]
    round_idx = len(records) + 1
    prior_intent, cue_weights = load_user_preferences(diag=pre_diag)
    cand_a, cand_b = propose_next_pair(records, prior_intent=prior_intent)

    # Deterministic blind randomization mapping (X, Y) <-> (A, B)
    h_byte = hashlib.sha256(f"{state['song_name']}:round:{round_idx}".encode()).digest()[0]
    swap = (h_byte % 2) == 1
    x_intent, y_intent = (cand_b, cand_a) if swap else (cand_a, cand_b)

    pp = pool or PluginPool(enabled=True)
    rdir = session_dir / f"round_{round_idx:02d}"
    s0 = float(state["slice_start_s"])
    s_dur = float(state["slice_end_s"]) - s0
    song_name = str(state["song_name"])
    diag = pre_diag

    res_x = run_v11_song(
        Path(state["song_dir"]),
        rdir / "cand_X",
        intent=x_intent,
        cue_weights=cue_weights,
        slice_mode=True,
        slice_start_s=s0,
        slice_dur_s=s_dur,
        export_s1=False,
        pool=pp,
        precomputed_diag=diag,
    )
    res_y = run_v11_song(
        Path(state["song_dir"]),
        rdir / "cand_Y",
        intent=y_intent,
        cue_weights=cue_weights,
        slice_mode=True,
        slice_start_s=s0,
        slice_dur_s=s_dur,
        export_s1=False,
        pool=pp,
        precomputed_diag=diag,
    )

    wav_x_rel = f"round_{round_idx:02d}/cand_X/{song_name}_v11_listen_-14LUFS.wav"
    wav_y_rel = f"round_{round_idx:02d}/cand_Y/{song_name}_v11_listen_-14LUFS.wav"
    html_path = _write_ab_console_html(session_dir, song_name, round_idx, wav_x_rel, wav_y_rel, s0, s0 + s_dur)

    state["pending_round"] = {
        "round_idx": round_idx,
        "swap_xy": swap,
        "cand_X": x_intent.to_dict(),
        "cand_Y": y_intent.to_dict(),
        "telemetry_X": res_x.distance.to_dict(),
        "telemetry_Y": res_y.distance.to_dict(),
        "html_path": str(html_path),
    }
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    return {
        "round_idx": round_idx,
        "html_path": str(html_path),
        "wav_X": str(session_dir / wav_x_rel),
        "wav_Y": str(session_dir / wav_y_rel),
        "elapsed_s": round(res_x.elapsed_s + res_y.elapsed_s, 2),
    }


def record_ab_judgment(
    session_dir: Path,
    winner_xy: str,
    *,
    reasons: list[str] | None = None,
    memo: str = "",
    pref_path: Path = DEFAULT_PREF_PATH,
) -> dict[str, Any]:
    """Record user's blind X/Y choice, refit Pairwise GP, and persist updated user preferences."""
    state_path = session_dir / "session_state.json"
    if not state_path.exists():
        raise FileNotFoundError(f"No session_state.json found in {session_dir}")
    state = json.loads(state_path.read_text(encoding="utf-8"))
    pending = state.get("pending_round")
    if not pending:
        raise ValueError("No pending A/B round to record. Run v11-ab-start first.")

    w_norm = winner_xy.strip().upper()
    if w_norm not in ("X", "Y", "TIE"):
        raise ValueError(f"winner must be X, Y, or tie (got {winner_xy!r})")

    # Map blind X/Y back to internal A/B
    cand_a = pending["cand_X"]
    cand_b = pending["cand_Y"]
    tel_a = pending["telemetry_X"]
    tel_b = pending["telemetry_Y"]
    win_ab = "A" if w_norm == "X" else ("B" if w_norm == "Y" else "tie")
    reason_list = [r.strip() for r in (reasons or []) if r.strip()]

    rec = ComparisonRecord(
        round_idx=int(pending["round_idx"]),
        cand_a=cand_a,
        cand_b=cand_b,
        winner=win_ab,
        reasons=reason_list,
        memo=memo.strip(),
        telemetry_a=tel_a,
        telemetry_b=tel_b,
        timestamp=datetime.now().isoformat(timespec="seconds"),
    )
    state["history"].append(rec.__dict__)
    state["pending_round"] = None

    records = [ComparisonRecord(**h) for h in state["history"]]
    prior_intent, cue_weights = load_user_preferences(pref_path)
    best_intent = estimate_best_intent(records, prior_intent=prior_intent)

    if win_ab == "A":
        new_weights = update_distance_cue_weights(cue_weights, tel_a, tel_b, reason_list)
    elif win_ab == "B":
        new_weights = update_distance_cue_weights(cue_weights, tel_b, tel_a, reason_list)
    else:
        new_weights = cue_weights

    # Persist multi-song context-conditioned anchor bank (NEVER overwrite other songs' anchors!)
    pref_path.parent.mkdir(parents=True, exist_ok=True)
    existing_pref: dict[str, Any] = {}
    if pref_path.exists():
        existing_pref = json.loads(pref_path.read_text(encoding="utf-8"))
    song_anchors: dict[str, dict[str, Any]] = dict(existing_pref.get("song_anchors") or {})

    diag_dict = state.get("diagnosis", {})
    bk_d = diag_dict.get("backing", {})
    v_d = diag_dict.get("vocal", {})
    song_feat = {
        "packing_density": round(float(bk_d.get("packing_density", 0.5)), 4),
        "spectral_tilt_db_per_oct": round(float(bk_d.get("spectral_tilt_db_per_oct", -5.2)), 4),
        "mid_occupancy": round(float(bk_d.get("mid_occupancy", 0.3)), 4),
        "diffuse_energy_ratio": round(float(bk_d.get("diffuse_energy_ratio", 0.25)), 4),
        "syllable_rate_hz": round(float(v_d.get("syllable_rate_hz", 4.5)), 4),
        "tempo_bpm": round(float(diag_dict.get("tempo_bpm", 120.0)), 2),
        "backing_archetype": str(bk_d.get("backing_archetype", "unknown")),
    }
    song_anchors[str(state["song_name"])] = {
        "song_features": song_feat,
        "best_intent": best_intent.to_dict(),
        "rounds_completed": len(records),
        "updated_at": datetime.now().isoformat(timespec="seconds"),
    }
    total_all = sum(int(a.get("rounds_completed", 0)) for a in song_anchors.values())

    pref_payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "total_comparisons": total_all,
        "anchor_count": len(song_anchors),
        "last_song": state["song_name"],
        "macro_intent": best_intent.to_dict(),
        "distance_cue_weights": new_weights.to_dict(),
        "song_anchors": song_anchors,
    }
    pref_path.write_text(json.dumps(pref_payload, ensure_ascii=False, indent=2), encoding="utf-8")
    state["current_best_intent"] = best_intent.to_dict()
    state["current_cue_weights"] = new_weights.to_dict()
    state_path.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")

    return {
        "rounds_completed": len(records),
        "best_intent": best_intent.to_dict(),
        "distance_cue_weights": new_weights.to_dict(),
        "pref_path": str(pref_path.resolve()),
        "anchor_count": len(song_anchors),
    }


def rebuild_anchor_bank(
    sessions_root: Path = Path("data/v11_ab_sessions"),
    pref_path: Path = DEFAULT_PREF_PATH,
) -> dict[str, Any]:
    """Rebuild multi-song `song_anchors` in `v11_user_preferences.json` from all saved song sessions."""
    song_anchors: dict[str, dict[str, Any]] = {}
    latest_weights = DistanceCueWeights()
    latest_intent = V11MacroIntent()
    last_song = ""

    if sessions_root.exists():
        for st_path in sorted(sessions_root.glob("*/session_state.json")):
            st = json.loads(st_path.read_text(encoding="utf-8"))
            hist = st.get("history") or []
            if not hist:
                continue
            recs = [ComparisonRecord(**h) for h in hist]
            best_i = estimate_best_intent(recs)
            diag_dict = st.get("diagnosis", {})
            bk_d = diag_dict.get("backing", {})
            v_d = diag_dict.get("vocal", {})
            sname = str(st.get("song_name", st_path.parent.name))
            song_anchors[sname] = {
                "song_features": {
                    "packing_density": round(float(bk_d.get("packing_density", 0.5)), 4),
                    "spectral_tilt_db_per_oct": round(float(bk_d.get("spectral_tilt_db_per_oct", -5.2)), 4),
                    "mid_occupancy": round(float(bk_d.get("mid_occupancy", 0.3)), 4),
                    "diffuse_energy_ratio": round(float(bk_d.get("diffuse_energy_ratio", 0.25)), 4),
                    "syllable_rate_hz": round(float(v_d.get("syllable_rate_hz", 4.5)), 4),
                    "tempo_bpm": round(float(diag_dict.get("tempo_bpm", 120.0)), 2),
                    "backing_archetype": str(bk_d.get("backing_archetype", "unknown")),
                },
                "best_intent": best_i.to_dict(),
                "rounds_completed": len(recs),
                "updated_at": str(hist[-1].get("timestamp", "")),
            }
            if st.get("current_cue_weights"):
                latest_weights = DistanceCueWeights.from_dict(st["current_cue_weights"])
            latest_intent = best_i
            last_song = sname

    # Touch helper symbol to keep imports crisp
    _ = song_context_features
    pref_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "updated_at": datetime.now().isoformat(timespec="seconds"),
        "total_comparisons": sum(int(a["rounds_completed"]) for a in song_anchors.values()),
        "anchor_count": len(song_anchors),
        "last_song": last_song,
        "macro_intent": latest_intent.to_dict(),
        "distance_cue_weights": latest_weights.to_dict(),
        "song_anchors": song_anchors,
    }
    pref_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return payload
