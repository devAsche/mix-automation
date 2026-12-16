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
from scipy import ndimage, signal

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
    *,
    inst_stereo: np.ndarray | None = None,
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
            inst_stereo=inst_stereo,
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


def _rbj_peaking_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * min(float(freq_hz), 0.45 * sr) / float(sr)
    cw = float(np.cos(w0))
    alpha = float(np.sin(w0)) / (2.0 * max(float(q), 0.1))
    b = np.array([1.0 + alpha * a, -2.0 * cw, 1.0 - alpha * a], dtype=np.float64)
    den = np.array([1.0 + alpha / a, -2.0 * cw, 1.0 - alpha / a], dtype=np.float64)
    return (np.concatenate([b, den]) / den[0])[None, :]


def _rbj_high_shelf_sos(freq_hz: float, gain_db: float, q: float, sr: int) -> np.ndarray:
    a = 10.0 ** (float(gain_db) / 40.0)
    w0 = 2.0 * np.pi * min(float(freq_hz), 0.45 * sr) / float(sr)
    cw = float(np.cos(w0))
    sw = float(np.sin(w0))
    alpha = sw / (2.0 * max(float(q), 0.1))
    t = 2.0 * np.sqrt(a) * alpha
    b0 = a * ((a + 1.0) + (a - 1.0) * cw + t)
    b1 = -2.0 * a * ((a - 1.0) + (a + 1.0) * cw)
    b2 = a * ((a + 1.0) + (a - 1.0) * cw - t)
    a0 = (a + 1.0) - (a - 1.0) * cw + t
    a1 = 2.0 * ((a - 1.0) - (a + 1.0) * cw)
    a2 = (a + 1.0) - (a - 1.0) * cw - t
    return (np.array([b0, b1, b2, a0, a1, a2], dtype=np.float64) / a0)[None, :]


def _measure_stem_upper_rel_db(audio: np.ndarray, sr: int) -> tuple[float, float] | None:
    """Measure active-frame (1.6-4 kHz, 4-12 kHz) energy relative to 200-1600 Hz vocal body."""
    x = np.asarray(audio, dtype=np.float64)
    hop = max(64, int(0.05 * sr))
    nf = len(x) // hop
    if nf < 12:
        return None
    fr = np.sqrt(np.mean(x[: nf * hop].reshape(nf, hop) ** 2, axis=1))
    pk = float(np.max(fr))
    if pk < 1e-5:
        return None
    act = fr > (pk * 0.05)
    if int(np.count_nonzero(act)) < 16:
        return None
    seg = x[: nf * hop].reshape(nf, hop)[act].ravel()
    nper = min(4096, len(seg))
    freqs, psd = signal.welch(seg, fs=sr, nperseg=nper)
    body = float(np.sum(psd[(freqs >= 200.0) & (freqs < 1600.0)])) + 1e-20
    um = float(np.sum(psd[(freqs >= 1600.0) & (freqs < 4000.0)])) + 1e-20
    hi = float(np.sum(psd[(freqs >= 4000.0) & (freqs < 12000.0)])) + 1e-20
    return float(10.0 * np.log10(um / body)), float(10.0 * np.log10(hi / body))


def match_same_role_stem_tonal_balance(
    pre_audios: list[np.ndarray],
    clips: list[StemPhraseClip],
    sr: int,
    *,
    strength: float = 0.75,
    deadband_db: float = 2.0,
    max_cut_db: float = 3.8,
    max_boost_db: float = 1.8,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Gently tame extreme upper-band tonal outliers among multi-take main stems of the SAME role.

    - Leaves cleanly recorded uniform takes (within +-deadband_db) 100% untouched (0.0 dB).
    - Never matches quiet verses against belted choruses (only compares within the same role;
      uses song-wide main median as 3rd tie-breaker when a role has exactly 2 stems).
    - Operates directly on `pre_audios` so Studio One 5.5 `lead_stem_XX_pre.wav` matches 1:1.
    """
    st = float(np.clip(strength, 0.0, 1.0))
    if st <= 0.02 or len(pre_audios) < 2 or not clips:
        return list(pre_audios), {"enabled": False, "adjusted": []}

    # Determine each stem's dominant section role by total clip duration
    dur_by_stem_role: dict[int, dict[str, float]] = {}
    for c in clips:
        d_s = max(0.0, float(c.end_s) - float(c.start_s))
        dur_by_stem_role.setdefault(c.stem_index, {})
        dur_by_stem_role[c.stem_index][c.role] = dur_by_stem_role[c.stem_index].get(c.role, 0.0) + d_s

    meas: dict[int, tuple[float, float]] = {}
    role_of_stem: dict[int, str] = {}
    for idx0, audio in enumerate(pre_audios):
        s_idx = idx0 + 1
        r_map = dur_by_stem_role.get(s_idx)
        if not r_map:
            continue
        m = _measure_stem_upper_rel_db(audio, sr)
        if m is None:
            continue
        meas[s_idx] = m
        role_of_stem[s_idx] = max(r_map, key=lambda r: r_map[r])

    if len(meas) < 2:
        return list(pre_audios), {"enabled": False, "adjusted": []}

    song_med_um = float(np.median([v[0] for v in meas.values()]))
    song_med_hi = float(np.median([v[1] for v in meas.values()]))

    by_role: dict[str, list[int]] = {}
    for s_idx, rname in role_of_stem.items():
        by_role.setdefault(rname, []).append(s_idx)

    out_audios = [np.asarray(a, dtype=np.float32) for a in pre_audios]
    adjusted_rows: list[dict[str, Any]] = []

    for rname, s_idxs in sorted(by_role.items()):
        if len(s_idxs) < 2:
            continue
        ums = [meas[i][0] for i in s_idxs]
        his = [meas[i][1] for i in s_idxs]
        if len(s_idxs) == 2:
            ref_um = float(np.median([ums[0], ums[1], song_med_um]))
            ref_hi = float(np.median([his[0], his[1], song_med_hi]))
        else:
            ref_um = float(np.median(ums))
            ref_hi = float(np.median(his))

        for s_idx in s_idxs:
            cur_um, cur_hi = meas[s_idx]
            ex_um = cur_um - ref_um
            ex_hi = cur_hi - ref_hi
            g_um = 0.0
            if abs(ex_um) > deadband_db:
                g_um = float(
                    np.clip(
                        -st * (ex_um - np.sign(ex_um) * deadband_db),
                        -max_cut_db,
                        max_boost_db,
                    )
                )
            g_hi = 0.0
            if abs(ex_hi) > deadband_db:
                g_hi = float(
                    np.clip(
                        -st * (ex_hi - np.sign(ex_hi) * deadband_db),
                        -max_cut_db,
                        max_boost_db,
                    )
                )
            if abs(g_um) < 0.30 and abs(g_hi) < 0.30:
                continue
            y = out_audios[s_idx - 1].astype(np.float64)
            if abs(g_um) >= 0.30:
                y = signal.sosfilt(_rbj_peaking_sos(2600.0, g_um, 0.95, sr), y)
            if abs(g_hi) >= 0.30:
                y = signal.sosfilt(_rbj_high_shelf_sos(4500.0, g_hi, 0.707, sr), y)
            out_audios[s_idx - 1] = y.astype(np.float32)
            adjusted_rows.append(
                {
                    "stem_index": s_idx,
                    "role": rname,
                    "um_excess_db": round(ex_um, 2),
                    "hi_excess_db": round(ex_hi, 2),
                    "applied_um_2k6_db": round(g_um, 2),
                    "applied_hi_shelf_4k5_db": round(g_hi, 2),
                }
            )

    return out_audios, {
        "enabled": True,
        "strength": round(st, 2),
        "deadband_db": round(float(deadband_db), 2),
        "adjusted": adjusted_rows,
    }


def match_same_role_section_tonal_balance(
    tracks: list[np.ndarray],
    role_rows: list[dict[str, Any]],
    sr: int,
    *,
    strength: float = 0.88,
    chorus_deadband_db: float = 2.2,
    non_chorus_joint_deadband_db: float = 3.5,
    target_residual_db: float = 0.8,
    max_cut_db: float = 6.0,
    crossfade_s: float = 0.6,
) -> tuple[list[np.ndarray], dict[str, Any]]:
    """Tame harsh/bright outlier sections within the SAME (mix_role, orig_type) group.

    Works identically on both multi-stem leads (preserving Studio One 5.5 1:1 `lead_stem_XX_pre.wav`
    parity) and single-stem leads:
      - Bright-outlier CUT-ONLY (never boosts noise floors in dark/quiet sections).
      - Leaves cleanly recorded uniform choruses (<= +2.2 dB above role median, e.g. Eva/Kokoronashi)
        and soft breathy verses/prechoruses (requiring BOTH um & hi > +3.5 dB) 100% untouched.
      - Uses sequential 2-stage residual measurement (2.6 kHz bell -> re-measure 4-12 kHz -> 4.6 kHz
        high shelf) so filter-skirt overlap never under- or over-corrects.
    """
    st = float(np.clip(strength, 0.0, 1.0))
    if st <= 0.02 or not tracks or not role_rows:
        return [np.asarray(a, dtype=np.float32) for a in tracks], {"enabled": False, "adjusted": []}

    n = len(tracks[0])
    ref_mono = np.sum([np.asarray(a, dtype=np.float64)[:n] for a in tracks], axis=0)

    by_group: dict[tuple[str, str], list[tuple[int, dict[str, Any], float, float]]] = {}
    for idx_r, row in enumerate(role_rows):
        rn = row.get("mix_role")
        if not rn:
            continue
        ot = str(row.get("orig_type") or rn)
        s0 = max(0, min(n, round(float(row["t0"]) * sr)))
        s1 = max(s0, min(n, round(float(row["t1"]) * sr)))
        if s1 - s0 < round(1.5 * sr):
            continue
        m = _measure_stem_upper_rel_db(ref_mono[s0:s1], sr)
        if m is None:
            continue
        by_group.setdefault((str(rn), ot), []).append((idx_r, row, m[0], m[1]))

    section_fixes: list[tuple[int, int, float, float, dict[str, Any]]] = []
    for (rn, ot), items in sorted(by_group.items()):
        if len(items) < 2:
            continue
        med_um = float(np.median([it[2] for it in items]))
        med_hi = float(np.median([it[3] for it in items]))
        for _idx_r, row, cur_um, cur_hi in items:
            ex_um = cur_um - med_um
            ex_hi = cur_hi - med_hi
            if rn == "chorus":
                triggered = (ex_um > chorus_deadband_db) or (ex_hi > chorus_deadband_db)
                db_thr = chorus_deadband_db
            else:
                triggered = (ex_um > non_chorus_joint_deadband_db) and (
                    ex_hi > non_chorus_joint_deadband_db
                )
                db_thr = non_chorus_joint_deadband_db
            if not triggered:
                continue

            s0 = max(0, min(n, round(float(row["t0"]) * sr)))
            s1 = max(s0, min(n, round(float(row["t1"]) * sr)))
            k_um = float(np.clip((ex_um - db_thr) / 1.2, 0.0, 1.0))
            k_hi = float(np.clip((ex_hi - db_thr) / 1.2, 0.0, 1.0))
            g_um = 0.0
            g_hi = 0.0
            seg_raw = ref_mono[s0:s1]
            ex_hi_res = ex_hi
            for _it in range(2):
                seg_cur = seg_raw
                if abs(g_um) >= 0.25:
                    seg_cur = signal.sosfilt(_rbj_peaking_sos(2550.0, g_um, 0.70, sr), seg_cur)
                if abs(g_hi) >= 0.25:
                    seg_cur = signal.sosfilt(_rbj_high_shelf_sos(4400.0, g_hi, 0.707, sr), seg_cur)
                m_cur = _measure_stem_upper_rel_db(seg_cur, sr)
                if m_cur is None:
                    break
                res_um = m_cur[0] - med_um
                if ex_um > db_thr and res_um > target_residual_db:
                    d_um = -st * max(k_um, 0.5) * (res_um - target_residual_db)
                    g_um = float(np.clip(g_um + d_um, -max_cut_db, 0.0))
                seg_after_um = (
                    signal.sosfilt(_rbj_peaking_sos(2550.0, g_um, 0.70, sr), seg_raw)
                    if abs(g_um) >= 0.25
                    else seg_raw
                )
                if abs(g_hi) >= 0.25:
                    seg_after_um = signal.sosfilt(
                        _rbj_high_shelf_sos(4400.0, g_hi, 0.707, sr), seg_after_um
                    )
                m_hi = _measure_stem_upper_rel_db(seg_after_um, sr)
                ex_hi_res = (m_hi[1] - med_hi) if m_hi is not None else ex_hi
                if ex_hi_res > target_residual_db and (ex_hi > db_thr or ex_hi_res > db_thr):
                    d_hi = -st * max(k_hi, 0.5) * (ex_hi_res - target_residual_db)
                    g_hi = float(np.clip(g_hi + d_hi, -max_cut_db, 0.0))

            if abs(g_um) < 0.30 and abs(g_hi) < 0.30:
                continue
            section_fixes.append(
                (
                    s0,
                    s1,
                    g_um,
                    g_hi,
                    {
                        "label": str(row.get("label", "")),
                        "role": rn,
                        "orig_type": ot,
                        "t0": round(float(row["t0"]), 2),
                        "t1": round(float(row["t1"]), 2),
                        "um_excess_db": round(ex_um, 2),
                        "hi_excess_db": round(ex_hi, 2),
                        "hi_residual_after_db": round(ex_hi_res, 2),
                        "applied_um_2k55_db": round(g_um, 2),
                        "applied_hi_shelf_4k4_db": round(g_hi, 2),
                    },
                )
            )

    if not section_fixes:
        return [np.asarray(a, dtype=np.float32) for a in tracks], {
            "enabled": True,
            "strength": round(st, 2),
            "adjusted": [],
        }

    xf_n = max(16, round(float(crossfade_s) * sr))
    pad_n = max(xf_n, round(0.5 * sr))
    out_tracks: list[np.ndarray] = []
    for arr in tracks:
        y = np.asarray(arr, dtype=np.float64)[:n].copy()
        for s0, s1, g_um, g_hi, _meta in section_fixes:
            if float(np.max(np.abs(y[s0:s1]))) < 1e-5:
                continue
            p0 = max(0, s0 - pad_n)
            p1 = min(n, s1 + pad_n)
            seg_f = y[p0:p1].copy()
            if abs(g_um) >= 0.30:
                seg_f = signal.sosfilt(_rbj_peaking_sos(2550.0, g_um, 0.70, sr), seg_f)
            if abs(g_hi) >= 0.30:
                seg_f = signal.sosfilt(_rbj_high_shelf_sos(4400.0, g_hi, 0.707, sr), seg_f)
            seg_core = seg_f[s0 - p0 : s1 - p0]
            seg_len = s1 - s0
            w = np.ones(seg_len, dtype=np.float64)
            fn = min(xf_n, seg_len // 3)
            if fn > 1:
                ramp = 0.5 * (1.0 - np.cos(np.linspace(0.0, np.pi, fn)))
                w[:fn] = ramp
                w[-fn:] = ramp[::-1]
            y[s0:s1] = (1.0 - w) * y[s0:s1] + w * seg_core
        out_tracks.append(y.astype(np.float32))

    return out_tracks, {
        "enabled": True,
        "strength": round(st, 2),
        "chorus_deadband_db": round(float(chorus_deadband_db), 2),
        "non_chorus_joint_deadband_db": round(float(non_chorus_joint_deadband_db), 2),
        "adjusted": [meta for *_rest, meta in section_fixes],
    }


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
