"""v9.8.1 overlap-preserving individual main-vocal stem discovery, cleaning & phrase clipping.

Never bakes overlapping main vocal tracks (`main 1`, `main 2`, `main 3`, etc.) into a single
merged WAV. Each raw main stem stays an independent 1-channel Mono audio file throughout
RX cleaning, syllable micro-levelling, unbroken phrase clip extraction, and Studio One 5.5
export (child tracks -> Section Group Bus `Lead A/B/C` -> `Vocal Bus`).
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage

from mix_automation.config.plugin_registry import get_plugin_map
from mix_automation.dsp.vst3_adapter import configure_rx10_voice_denoise, set_vst3_param_strict
from mix_automation.io.audio_loader import (
    _classify_filename_role,
    _deduplicate_stem_records,
    filename_section_hint,
    load_audio,
    strip_silence_gate,
)
from mix_automation.v8 import chain as v8_chain
from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v9 import chain as v9_chain
from mix_automation.v9 import dsp as v9_dsp
from mix_automation.v9.config import V9Profile

ROLE_SHORT_PREFIX: dict[str, str] = {
    "verse": "Lead A",
    "prechorus": "Lead B",
    "chorus": "Lead C",
}


@dataclass(frozen=True)
class IndividualMainStem:
    """One unmerged original main vocal track kept clean & independent."""

    index: int            # 1-based display index
    tag: str              # Short human-readable stem name (e.g. 'main 1', 'A小さいとこ')
    source_file: str      # Original filename
    raw_mono: np.ndarray  # Silence-gated unmerged raw audio (length n)


@dataclass(frozen=True)
class StemPhraseClip:
    """One unbroken vocal phrase belonging strictly to a single unmerged stem & section role."""

    stem_index: int
    stem_tag: str
    role: str
    start_s: float
    end_s: float
    pre_trim_db: float
    label: str


def _short_main_tag(path: Path, fallback_idx: int) -> str:
    """Extract clean readable main-stem suffix (e.g. 'main 1' from 'エバ修正後 - edエバ - main 1.wav')."""
    base = path.stem.split(" - ")[-1].strip()
    base = re.sub(r"[^\w\u3040-\u30ff\u4e00-\u9fff +-]+", "_", base).strip(" _")
    return base[:22] or f"main {fallback_idx}"


def discover_individual_main_stems(
    stem_files: list[Path],
    target_sr: int,
    total_len: int,
) -> tuple[list[IndividualMainStem], list[str]]:
    """Load and deduplicate every `role == 'main'` stem WITHOUT summing them together."""
    import soundfile as sf

    raw_recs: list[dict[str, Any]] = []
    for p in sorted(stem_files):
        role = _classify_filename_role(p.stem)
        if role != "main":
            continue
        try:
            orig_ch = sf.info(str(p)).channels
        except Exception:  # noqa: BLE001
            orig_ch = 2
        m, _ = load_audio(p, target_sr=target_sr, mono=True)
        if float(np.max(np.abs(m))) < 10.0 ** (-75.0 / 20.0):
            continue
        raw_recs.append(
            {
                "path": p,
                "orig_channels": orig_ch,
                "mtime": p.stat().st_mtime,
                "mono": m,
                "role": role,
            }
        )
    if not raw_recs:
        return [], []

    deduped, skipped = _deduplicate_stem_records(raw_recs, sr=target_sr)
    # Sort naturally by filename so main 1, main 2, main 3 appear in intuitive order
    deduped.sort(key=lambda r: r["path"].name)

    used_tags: dict[str, int] = {}
    out: list[IndividualMainStem] = []
    for idx, rec in enumerate(deduped, start=1):
        base_tag = _short_main_tag(rec["path"], idx)
        cnt = used_tags.get(base_tag, 0) + 1
        used_tags[base_tag] = cnt
        tag = base_tag if cnt == 1 else f"{base_tag}_{cnt}"
        gated = strip_silence_gate(rec["mono"], target_sr)
        fitted = v8_chain.fit_len(gated, total_len)
        out.append(
            IndividualMainStem(
                index=idx,
                tag=tag,
                source_file=rec["path"].name,
                raw_mono=fitted.astype(np.float32),
            )
        )
    return out, skipped


def section_hints_from_stems(
    stems: list[IndividualMainStem],
    sr: int,
    frame_s: float = 0.25,
    merge_gap_s: float = 2.0,
    min_len_s: float = 1.0,
) -> list[tuple[float, float, str]]:
    """(t0, t1, 'chorus' | 'quiet') spans where a main stem named サビ / 落ち actually sings."""
    hop = max(1, round(sr * frame_s))
    out: list[tuple[float, float, str]] = []
    for st in stems:
        kind = filename_section_hint(Path(st.source_file).stem)
        if kind is None:
            continue
        x = np.asarray(st.raw_mono, dtype=np.float64)
        n_f = len(x) // hop
        if n_f == 0:
            continue
        rms = np.sqrt(np.mean(x[: n_f * hop].reshape(n_f, hop) ** 2, axis=1))
        act = rms > 10.0 ** (-55.0 / 20.0)
        act = ndimage.binary_closing(act, structure=np.ones(max(1, int(merge_gap_s / frame_s)), dtype=bool))
        labels, n_l = ndimage.label(act)
        for k in range(1, n_l + 1):
            idx = np.where(labels == k)[0]
            t0, t1 = idx[0] * frame_s, (idx[-1] + 1) * frame_s
            if t1 - t0 >= min_len_s:
                out.append((float(t0), float(t1), kind))
    return sorted(out)


def clean_individual_main_stems(
    stems: list[IndividualMainStem],
    sr: int,
    log: v8_chain.StageLog,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray]:
    """Run input trim + RX Mouth De-click + RX Voice De-noise per stem WITHOUT merging overlaps.

    Uses one shared input trim gain `g0` computed from the summed reference so relative take
    levels across stems remain 100% faithful.
    """
    n = len(stems[0].raw_mono)
    raw_sum = np.sum([s.raw_mono.astype(np.float64) for s in stems], axis=0).astype(np.float32)
    _, g0 = v8_chain._level_to(raw_sum, sr, v9_chain.LEAD_WORK_LEVEL_DB)
    lin0 = float(10.0 ** (g0 / 20.0))
    log.add(
        {
            "stage": "lead_input_trim",
            "plugin": None,
            "gain_db": round(g0, 3),
            "target_active_dbfs": v9_chain.LEAD_WORK_LEVEL_DB,
            "individual_main_stems": len(stems),
        }
    )

    pmap = get_plugin_map()
    plug_dc, rec_dc = v8_chain.load_stage_plugin(pmap["rx10_mouth_declick"])
    set_vst3_param_strict(plug_dc, "global_bypass", False)
    set_vst3_param_strict(plug_dc, "output_clicks_only", False)
    set_vst3_param_strict(plug_dc, "sensitivity", 4.0)

    plug_dn, rec_dn = v8_chain.load_stage_plugin(pmap["rx10_voice_denoise"])
    configure_rx10_voice_denoise(plug_dn, reduction_db=3.5)

    cleaned: list[np.ndarray] = []
    for s in stems:
        x = (s.raw_mono.astype(np.float64) * lin0).astype(np.float32)
        act_m = v8_dsp.active_mask(x, sr)
        sm = np.zeros(n, dtype=np.float32)
        for idx in np.flatnonzero(act_m):
            sm[idx * v8_dsp.HOP : min(n, idx * v8_dsp.HOP + v8_dsp.N_FFT)] = 1.0
        spans = v9_chain._active_padded_spans(sm, n, sr, pad_s=1.0)
        if not spans:
            cleaned.append(np.zeros(n, dtype=np.float32))
            continue
        y = v9_chain._run_plug_on_spans(plug_dc, x, spans, sr, mono_only=False)
        y = v9_chain._run_plug_on_spans(plug_dn, y, spans, sr, mono_only=False)
        cleaned.append(y.astype(np.float32))

    clean_sum = np.sum([c.astype(np.float64) for c in cleaned], axis=0).astype(np.float32)
    log.add({"stage": "lead_mouth_declick", **rec_dc, "per_stem_count": len(stems)})
    log.add({"stage": "lead_voice_denoise", **rec_dn, "per_stem_count": len(stems)})
    return cleaned, clean_sum, v8_dsp.active_mask(clean_sum, sr)


def micro_level_individual_main_stems(
    cleaned_stems: list[np.ndarray],
    smap: Any | None,
    sr: int,
    profile: V9Profile,
    log: v8_chain.StageLog,
) -> tuple[list[np.ndarray], np.ndarray, np.ndarray, dict[str, Any]]:
    """Run consonant-safe section-local syllable micro-level per unmerged stem."""
    spans = None if smap is None else [(float(s["t0"]), float(s["t1"])) for s in smap.sections]
    leveled: list[np.ndarray] = []
    last_stats: dict[str, Any] = {}
    for x in cleaned_stems:
        if float(np.max(np.abs(x))) < 1e-5:
            leveled.append(np.zeros_like(x))
            continue
        y, st = v9_dsp.syllable_micro_level(
            x,
            sr=sr,
            strength=profile.micro_level_strength,
            max_cut_db=profile.micro_level_max_cut_db,
            max_boost_db=profile.micro_level_max_boost_db,
            section_spans=spans,
        )
        leveled.append(y.astype(np.float32))
        last_stats = st

    summed = np.sum([y.astype(np.float64) for y in leveled], axis=0).astype(np.float32)
    summed_trim, g_post = v8_chain._level_to(summed, sr, v9_chain.LEAD_WORK_LEVEL_DB)
    lin_post = float(10.0 ** (g_post / 20.0))
    leveled_trimmed = [(y.astype(np.float64) * lin_post).astype(np.float32) for y in leveled]

    log.add(
        {
            "stage": "lead_syllable_micro_level",
            "plugin": None,
            "dsp": "v9.dsp.syllable_micro_level (per_stem)",
            "per_stem_count": len(leveled_trimmed),
            **last_stats,
        }
    )
    log.add({"stage": "lead_pre_eq_trim", "plugin": None, "gain_db": round(g_post, 3)})
    return leveled_trimmed, summed_trim, v8_dsp.active_mask(summed_trim, sr), last_stats


def _find_quietest_split_s(
    audio: np.ndarray,
    sr: int,
    boundary_s: float,
    lo_s: float,
    hi_s: float,
    search_rad_s: float = 0.55,
) -> float:
    """Place a necessary section split at the quietest local RMS valley near `boundary_s`."""
    a = max(lo_s + 0.1, boundary_s - search_rad_s)
    b = min(hi_s - 0.1, boundary_s + search_rad_s)
    if b <= a + 0.05:
        return float(np.clip(boundary_s, lo_s, hi_s))
    win = max(1, int(0.04 * sr))
    step = max(1, int(0.01 * sr))
    ia, ib = int(a * sr), int(b * sr)
    seg = audio[ia:ib].astype(np.float64) ** 2
    if len(seg) <= win:
        return float(np.clip(boundary_s, lo_s, hi_s))
    cs = np.concatenate([[0.0], np.cumsum(seg)])
    idx = np.arange(0, len(seg) - win, step)
    energies = (cs[idx + win] - cs[idx]) / win
    best_i = int(idx[int(np.argmin(energies))]) + win // 2
    return float((ia + best_i) / sr)


def extract_unbroken_phrase_clips(
    stems: list[IndividualMainStem],
    pre_audios: list[np.ndarray],
    role_rows: list[dict[str, Any]],
    sr: int,
    *,
    gap_bridge_s: float = 0.45,
    pre_pad_s: float = 0.22,
    post_pad_s: float = 0.28,
    min_island_s: float = 0.08,
    rms_thresh: float = 1.5e-3,
) -> list[StemPhraseClip]:
    """Extract clean unbroken phrase AudioEvents per stem, assigned to section roles without mid-word cuts.

    - Keeps every phrase island unbroken (with breath/tail padding) and assigns it to the section
      role that holds the majority of its vocal energy.
    - Only splits a single continuous island across a section boundary if BOTH sides carry >= 1.5 s
      of active singing, placing the split at the quietest local RMS valley.
    - Adjacent clips within the same stem never overlap each other.
    """
    if not stems or not role_rows:
        return []

    dur_s = len(pre_audios[0]) / float(sr)
    hop = max(1, int(0.05 * sr))
    bridge_frames = max(1, round(gap_bridge_s / 0.05))

    # Collect section boundaries where mix_role actually changes
    role_change_bounds: list[float] = []
    for i in range(len(role_rows) - 1):
        if role_rows[i].get("mix_role") != role_rows[i + 1].get("mix_role"):
            role_change_bounds.append(float(role_rows[i]["t1"]))

    all_clips: list[StemPhraseClip] = []
    for stem, audio in zip(stems, pre_audios, strict=True):
        n = len(audio)
        nf = int(np.ceil(n / hop))
        padded = np.pad(audio, (0, nf * hop - n))
        rms = np.sqrt(np.mean(padded.reshape(nf, hop) ** 2, axis=1))
        act = rms > rms_thresh
        if not np.any(act):
            continue
        closed = ndimage.binary_closing(act, structure=np.ones(bridge_frames, dtype=bool))
        lbl, n_isl = ndimage.label(closed)

        raw_spans: list[tuple[float, float]] = []
        for k in range(1, n_isl + 1):
            pts = np.flatnonzero(lbl == k)
            t0 = float(pts[0]) * 0.05
            t1 = min(dur_s, float(pts[-1] + 1) * 0.05)
            if t1 - t0 < min_island_s:
                continue
            # Check if this continuous island spans a role-change boundary with >= 1.5s active on BOTH sides
            sub_spans = [(t0, t1)]
            for bnd in role_change_bounds:
                next_subs: list[tuple[float, float]] = []
                for sa, sb in sub_spans:
                    if sa + 1.5 < bnd < sb - 1.5:
                        f_a, f_b, f_m = int(sa / 0.05), int(sb / 0.05), int(bnd / 0.05)
                        left_act = float(np.count_nonzero(act[f_a:f_m])) * 0.05
                        right_act = float(np.count_nonzero(act[f_m:f_b])) * 0.05
                        if left_act >= 1.5 and right_act >= 1.5:
                            cut_s = _find_quietest_split_s(audio, sr, bnd, sa, sb)
                            next_subs.append((sa, cut_s))
                            next_subs.append((cut_s, sb))
                            continue
                    next_subs.append((sa, sb))
                sub_spans = next_subs
            raw_spans.extend(sub_spans)

        if not raw_spans:
            continue

        # Add breath/tail padding while preventing adjacent clips of the SAME stem from overlapping
        padded_spans: list[tuple[float, float]] = []
        for idx_s, (t0, t1) in enumerate(raw_spans):
            p0 = max(0.0, t0 - pre_pad_s)
            p1 = min(dur_s, t1 + post_pad_s)
            if idx_s > 0:
                prev_end_raw = raw_spans[idx_s - 1][1]
                mid = 0.5 * (prev_end_raw + t0)
                if p0 < prev_end_raw or (padded_spans and p0 < padded_spans[-1][1]):
                    p0 = mid
                    if padded_spans:
                        padded_spans[-1] = (padded_spans[-1][0], round(min(padded_spans[-1][1], p0), 4))
            padded_spans.append((round(p0, 4), round(p1, 4)))

        # Assign each unbroken clip to the section row with highest vocal RMS energy overlap
        for idx_c, (c0, c1) in enumerate(padded_spans, start=1):
            if c1 - c0 < 0.08:
                continue
            best_row = role_rows[0]
            best_energy = -1.0
            mid_c = 0.5 * (c0 + c1)
            nearest_row = min(
                role_rows, key=lambda r: abs(0.5 * (float(r["t0"]) + float(r["t1"])) - mid_c)
            )
            for row in role_rows:
                ov0 = max(c0, float(row["t0"]))
                ov1 = min(c1, float(row["t1"]))
                if ov1 <= ov0:
                    continue
                seg = audio[int(ov0 * sr) : int(ov1 * sr)]
                e = float(np.sum(seg.astype(np.float64) ** 2))
                if e > best_energy:
                    best_energy = e
                    best_row = row
            chosen = best_row if best_energy > 0.0 else nearest_row
            rname = str(chosen.get("mix_role") or "verse")
            pre_trim = float(np.clip(float(chosen.get("pre_trim_db") or 0.0), -6.0, 6.0))
            sec_lbl = str(chosen.get("label") or rname)
            all_clips.append(
                StemPhraseClip(
                    stem_index=stem.index,
                    stem_tag=stem.tag,
                    role=rname,
                    start_s=c0,
                    end_s=c1,
                    pre_trim_db=round(pre_trim, 3),
                    label=f"{stem.tag}_{sec_lbl}_{idx_c:02d}",
                )
            )
    return all_clips


def build_role_inputs_from_clips(
    pre_audios: list[np.ndarray],
    clips: list[StemPhraseClip],
    active_roles: list[str],
    n: int,
    sr: int,
    *,
    fade_ms: float = 15.0,
) -> dict[str, np.ndarray]:
    """Assemble exact pre-bus audio entering each Section Group Bus (`Lead A/B/C`) in Python.

    Matches Studio One's child-track AudioEvent playback 1:1 (each clip scaled by `pre_trim_db`).
    """
    fade_n = max(1, int(sr * fade_ms / 1000.0))
    out: dict[str, np.ndarray] = {r: np.zeros(n, dtype=np.float64) for r in active_roles}
    for c in clips:
        if c.role not in out:
            continue
        src = pre_audios[c.stem_index - 1]
        i0 = max(0, min(n, round(c.start_s * sr)))
        i1 = max(i0, min(n, round(c.end_s * sr)))
        if i1 - i0 < 4:
            continue
        seg = src[i0:i1].astype(np.float64) * (10.0 ** (c.pre_trim_db / 20.0))
        fn = min(fade_n, len(seg) // 4)
        if fn > 1:
            ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn)))
            seg[:fn] *= ramp
            seg[-fn:] *= ramp[::-1]
        out[c.role][i0:i1] += seg
    return {r: arr.astype(np.float32) for r, arr in out.items()}
