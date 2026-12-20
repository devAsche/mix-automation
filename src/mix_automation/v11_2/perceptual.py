"""Percept vector m of the v11.2 design (chapter 5), NumPy reference implementation (M0).

All values are measured on the vocal as heard against the backing (both at mix level, before the
master bus), on the timebase of the unprocessed vocal. Metrics that compare the processed vocal
with the unprocessed take (O, H delta, N, T) need ``raw_vocal``; without it they are NaN.

Sign conventions (pre-registered in docs/V11_2_M0_METRICS.md):
  A  audibility of sung syllables (SII-weighted band SNR on vowel nuclei)   higher = clearer
  C  audibility of attacks / consonants (bands >= f_cross)                  higher = clearer
  G  glimpse proportion: share of syllable T-F cells where the vocal beats
     the backing by GLIMPSE_LOCAL_SNR_DB (Cooke 2006); Gw = SII-weighted     higher = clearer
  PL partial loudness of the vocal nuclei over the backing (excess-loudness
     approximation of Moore et al. 1997), in dB-equivalent                   higher = louder/clearer
  O  onset protrusion added by the chain (processed - raw)                  lower  = less forward
  K  consonant-attack HF (>= f_sib_lo) relative to the vowel nuclei,
     processed - raw. Registered after the M4 / M4.1 blind tests, where the
     version with more K won all 5 decisive comparisons                   higher = clearer, nearer
     k_raw_db: the same ratio on the unprocessed take (a property of the performance: low for a
     murmured take), so k_raw_db + k_att_hf_db is the consonant prominence as heard
  H  envelope hold from the nucleus peak into the syllable tail (P50-P10)   lower  = denser
  X  low-mid SNR minus intelligibility-core SNR                             lower  = less boomy
  S  sibilant excess over the singer's own HF and the backing HF            lower  = less harsh
  N  rest / breath level relative to nuclei, processed - raw                lower  = cleaner rests
  T  within-nucleus spectral-centroid wobble, processed - raw               lower  = steadier
  R  decay rate of the recorded room after syllable offsets (raw only)      diagnostic
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import numpy as np

from mix_automation.v11.analyzer import align_signal_lag, estimate_vocal_f0_track, shift_aligned
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.auditory import (
    ErbBank,
    activity_threshold_db,
    adapted_envelopes,
    band_excitation,
    build_erb_bank,
    erb_bandwidth_hz,
    erb_number,
    erb_number_to_hz,
    sii_core_edges_hz,
    stft_power,
    to_db,
)
from mix_automation.v11_2.syllables import SyllableMap, segment_syllables

NAN = float("nan")


@dataclass(frozen=True)
class PerceptualMetrics:
    n_syllables: int
    a_median_db: float
    a_cvar_db: float
    a_spread_db: float
    a_frac_below0: float
    core_median_db: float
    core_cvar_db: float
    core_frac_below0: float
    c_median_db: float
    c_cvar_db: float
    g_mean: float
    g_cvar: float
    gw_mean: float
    gw_cvar: float
    pl_median_db: float
    pl_cvar_db: float
    o_bb_db: float
    o_hf_db: float
    o_adapt_mu: float
    k_att_hf_db: float
    k_raw_db: float
    h_db: float
    h_delta_db: float
    x_db: float
    s_db: float
    n_db: float
    t_delta_erb: float
    r_decay_db_per_s: float
    f_floor_hz: float
    f_cross_hz: float
    f_core_hi_hz: float
    f_sib_lo_hz: float
    lag_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {k: (round(v, K.REPORT_DECIMALS) if isinstance(v, float) else v) for k, v in asdict(self).items()}


def _mono(x: np.ndarray) -> np.ndarray:
    a = np.asarray(x, dtype=np.float64)
    if a.ndim == 1:
        return a
    return np.mean(a, axis=0) if a.shape[0] < a.shape[1] else np.mean(a, axis=1)


def cvar_low(values: np.ndarray, alpha: float | None = None) -> float:
    """Mean of the lowest ``alpha`` fraction (default CVAR_ALPHA, at least one value)."""
    v = np.sort(np.asarray(values, dtype=np.float64)[np.isfinite(values)])
    if v.size == 0:
        return NAN
    k = max(1, int(np.ceil((K.CVAR_ALPHA if alpha is None else alpha) * v.size)))
    return float(np.mean(v[:k]))


def voice_floor_hz(f0_track: np.ndarray) -> float:
    """Lower edge of the 2nd-harmonic region of the singer's low register (voice body floor)."""
    if f0_track.size == 0:
        return NAN
    h2 = K.SECOND_HARMONIC * float(np.percentile(f0_track, K.ROBUST_LOW_PERCENTILE))
    return float(h2 - 0.5 * float(erb_bandwidth_hz(h2)))


def _frame_idx(times: np.ndarray, t0: float, t1: float) -> np.ndarray:
    lo = int(np.searchsorted(times, t0, side="left"))
    hi = int(np.searchsorted(times, t1, side="right"))
    return np.arange(lo, max(lo, hi))


def _weighted_snr(ev: np.ndarray, eb: np.ndarray, w: np.ndarray) -> float:
    snr = np.clip(to_db(ev) - to_db(eb), -K.SII_AUDIBILITY_RANGE_DB, K.SII_AUDIBILITY_RANGE_DB)
    tot = float(np.sum(w))
    return float(np.sum(w * snr) / tot) if tot > 0.0 else NAN


def _centroid_erb(e: np.ndarray, bank: ErbBank) -> np.ndarray:
    c = erb_number(bank.center_hz)
    return (c @ e) / np.maximum(np.sum(e, axis=0), K.EPS_POWER)


def _sibilant_mask(e_ref: np.ndarray, bank: ErbBank, active: np.ndarray, split_hz: float) -> np.ndarray:
    hi = bank.center_hz >= split_hz
    return active & (np.sum(e_ref[hi], axis=0) > np.sum(e_ref[~hi], axis=0))


def sibilant_low_edge_hz(e_ref: np.ndarray, bank: ErbBank, sib: np.ndarray, fallback_hz: float) -> float:
    if int(np.count_nonzero(sib)) < K.SIBILANT_MIN_FRAMES:
        return fallback_hz
    cent = _centroid_erb(e_ref[:, sib], bank)
    return float(erb_number_to_hz(float(np.percentile(cent, K.ROBUST_LOW_PERCENTILE)) - K.ERB_STEP))


def measure_perceptual_detailed(
    vocal: np.ndarray,
    backing: np.ndarray,
    sr: int,
    *,
    raw_vocal: np.ndarray | None = None,
    syl_map: SyllableMap | None = None,
    with_adaptation: bool = True,
) -> tuple[PerceptualMetrics, dict[str, np.ndarray]]:
    v = _mono(vocal)
    b = _mono(backing)
    r = _mono(raw_vocal) if raw_vocal is not None else None
    n = min(v.size, b.size, r.size if r is not None else v.size)
    v, b = v[:n], b[:n]
    if r is not None:
        r = r[:n]
    ref = r if r is not None else v
    sm = syl_map or segment_syllables(ref, sr)

    lag = int(align_signal_lag(ref, v, sr)) if r is not None else 0
    v_al = shift_aligned(v, lag)
    b_al = shift_aligned(b, lag)

    freqs, times, pv = stft_power(v_al, sr)
    _, _, pb = stft_power(b_al, sr)
    bank = build_erb_bank(freqs, sr)
    ev = band_excitation(pv, bank)
    eb = band_excitation(pb, bank)
    er = band_excitation(stft_power(r, sr)[2], bank) if r is not None else None
    n_f = min(ev.shape[1], eb.shape[1], times.size, sm.frame_times_s.size)
    ev, eb, times = ev[:, :n_f], eb[:, :n_f], times[:n_f]
    if er is not None:
        er = er[:, :n_f]

    imp = bank.importance
    f_cross, f_core_hi = sii_core_edges_hz()
    core = bank.select(f_cross, f_core_hi)
    hi_cons = bank.center_hz >= f_cross
    hf = bank.center_hz >= f_core_hi
    w_v = imp @ ev
    in_sii = imp > 0.0
    imp_sii = imp[in_sii] / float(np.sum(imp[in_sii]))
    glimpse = (to_db(ev[in_sii]) - to_db(eb[in_sii])) > K.GLIMPSE_LOCAL_SNR_DB
    w_r = (imp @ er) if er is not None else None

    a_s: list[float] = []
    core_s: list[float] = []
    c_s: list[float] = []
    o_bb: list[float] = []
    o_hf: list[float] = []
    h_s: list[float] = []
    h_r: list[float] = []
    t_s: list[float] = []
    g_s: list[float] = []
    gw_s: list[float] = []
    pl_s: list[float] = []
    nuc_all: list[np.ndarray] = []
    att_all: list[np.ndarray] = []
    for syl in sm.syllables:
        nuc = _frame_idx(times, syl.nucleus_start_s, syl.nucleus_end_s)
        att = _frame_idx(times, syl.onset_s - K.ONSET_PRE_S, syl.attack_end_s)
        nuc = nuc[nuc < n_f]
        att = att[att < n_f]
        if nuc.size == 0:
            continue
        nuc_all.append(nuc)
        if att.size:
            att_all.append(att)
        ev_n = np.mean(ev[:, nuc], axis=1)
        eb_n = np.mean(eb[:, nuc], axis=1)
        a_s.append(_weighted_snr(ev_n, eb_n, imp))
        span = _frame_idx(times, syl.onset_s - K.ONSET_PRE_S, syl.end_s)
        span = span[span < n_f]
        if span.size:
            gl = glimpse[:, span]
            g_s.append(float(np.mean(gl)))
            gw_s.append(float(imp_sii @ np.mean(gl, axis=1)))
        alpha = K.LOUDNESS_EXPONENT
        pl = np.mean((ev[:, nuc] + eb[:, nuc]) ** alpha - eb[:, nuc] ** alpha, axis=1)
        pl_s.append(float(10.0 / alpha * np.log10(max(float(np.sum(pl)), K.EPS_POWER))))
        core_s.append(_weighted_snr(ev_n[core], eb_n[core], np.ones(int(np.count_nonzero(core)))))
        if att.size:
            c_s.append(_weighted_snr(np.mean(ev[:, att], axis=1)[hi_cons], np.mean(eb[:, att], axis=1)[hi_cons], imp[hi_cons]))
        tail = np.arange(int(np.searchsorted(times, syl.peak_s)), int(np.searchsorted(times, syl.end_s)))
        tail = tail[tail < n_f]
        if tail.size >= K.MIN_SPREAD_FRAMES:
            lv = to_db(w_v[tail])
            h_s.append(float(np.median(lv) - np.percentile(lv, K.ROBUST_LOW_PERCENTILE)))
        if er is not None and w_r is not None:
            if att.size:
                rv = float(to_db(np.mean(w_v[att])) - to_db(np.mean(w_v[nuc])))
                rr = float(to_db(np.mean(w_r[att])) - to_db(np.mean(w_r[nuc])))
                o_bb.append(rv - rr)
                hv = float(to_db(np.sum(ev[hf][:, att]) / att.size) - to_db(np.sum(ev[hf][:, nuc]) / nuc.size))
                hr = float(to_db(np.sum(er[hf][:, att]) / att.size) - to_db(np.sum(er[hf][:, nuc]) / nuc.size))
                o_hf.append(hv - hr)
            if tail.size >= K.MIN_SPREAD_FRAMES:
                lr = to_db(w_r[tail])
                h_r.append(float(np.median(lr) - np.percentile(lr, K.ROBUST_LOW_PERCENTILE)))
            if nuc.size >= K.MIN_SPREAD_FRAMES:
                t_s.append(float(np.std(_centroid_erb(ev[:, nuc], bank)) - np.std(_centroid_erb(er[:, nuc], bank))))

    a_arr = np.asarray(a_s)
    core_arr = np.asarray(core_s)
    c_arr = np.asarray(c_s)
    enough = a_arr.size >= K.MIN_SCORED_SYLLABLES

    def _med(x: list[float] | np.ndarray) -> float:
        arr = np.asarray(x, dtype=np.float64)
        return float(np.median(arr)) if arr.size >= K.MIN_SCORED_SYLLABLES else NAN

    # --- X: low-mid vs intelligibility-core SNR on vowel nuclei ---
    f0_track = estimate_vocal_f0_track(
        ref,
        sr,
        fmin_hz=K.SINGING_F0_MIN_HZ,
        fmax_hz=K.SINGING_F0_MAX_HZ,
        yin_threshold=K.YIN_THRESHOLD,
        min_periodicity=K.YIN_MIN_PERIODICITY,
        win_s=K.YIN_WIN_S,
        hop_s=K.YIN_HOP_S,
    )
    f_floor = voice_floor_hz(f0_track)
    active_ref = sm.level_db[:n_f] > sm.activity_threshold_db
    e_ref = er if er is not None else ev
    sib = _sibilant_mask(e_ref, bank, active_ref, f_core_hi)
    f_sib_lo = sibilant_low_edge_hz(e_ref, bank, sib, f_core_hi)
    x_db = NAN
    if nuc_all and np.isfinite(f_floor):
        fr = np.unique(np.concatenate(nuc_all))
        low = bank.select(f_floor, f_cross)
        mid = bank.select(f_cross, max(f_sib_lo, f_cross))
        if np.any(low) and np.any(mid):
            snr_low = to_db(np.sum(ev[low][:, fr])) - to_db(np.sum(eb[low][:, fr]))
            snr_mid = to_db(np.sum(ev[mid][:, fr])) - to_db(np.sum(eb[mid][:, fr]))
            x_db = float(snr_low - snr_mid)

    # --- K: consonant-attack HF relative to vowel nuclei, processed vs raw ---
    k_att = NAN
    k_raw = NAN
    if er is not None and nuc_all and att_all:
        fr_n = np.unique(np.concatenate(nuc_all))
        fr_a = np.unique(np.concatenate(att_all))
        hfk = bank.center_hz >= f_sib_lo

        def _k(e: np.ndarray) -> float:
            return float(to_db(np.mean(np.sum(e[hfk][:, fr_a], axis=0))) - to_db(np.mean(np.sum(e[:, fr_n], axis=0))))

        k_raw = _k(er)
        k_att = _k(ev) - k_raw

    # --- S: sibilant excess over own voiced HF (P90) and over the backing HF at that moment ---
    s_db = NAN
    sib_hf = bank.center_hz >= f_sib_lo
    voiced = active_ref & ~sib
    if int(np.count_nonzero(sib)) >= K.SIBILANT_MIN_FRAMES and int(np.count_nonzero(voiced)) >= K.SIBILANT_MIN_FRAMES:
        hv = to_db(np.sum(ev[sib_hf], axis=0))
        hb = to_db(np.sum(eb[sib_hf], axis=0))
        own_p90 = float(np.percentile(hv[voiced], K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE))
        over = np.minimum(hv[sib] - own_p90, hv[sib] - hb[sib])
        s_db = float(np.median(np.maximum(over, 0.0)))

    # --- N: rest level relative to nuclei, processed vs raw ---
    n_db = NAN
    rest = sm.rest_frames[:n_f]
    if w_r is not None and nuc_all and int(np.count_nonzero(rest)) >= K.SIBILANT_MIN_FRAMES:
        fr = np.unique(np.concatenate(nuc_all))
        rel_v = float(to_db(np.mean(w_v[rest])) - np.median(to_db(w_v[fr])))
        rel_r = float(to_db(np.mean(w_r[rest])) - np.median(to_db(w_r[fr])))
        n_db = rel_v - rel_r

    # --- R: recorded-room decay after syllable offsets (raw reference) ---
    slopes: list[float] = []
    d0, d1 = K.ROOM_DECAY_EVAL_S
    lvl_ref = sm.level_db
    syl_list = sm.syllables
    for i, syl in enumerate(syl_list):
        nxt = syl_list[i + 1].onset_s if i + 1 < len(syl_list) else times[-1]
        if nxt - syl.end_s < d1:
            continue
        idx = _frame_idx(sm.frame_times_s, syl.end_s + d0, syl.end_s + d1)
        if idx.size >= K.MIN_SPREAD_FRAMES:
            slopes.append(float(np.polyfit(sm.frame_times_s[idx], lvl_ref[idx], 1)[0]))
    r_decay = float(np.median(slopes)) if len(slopes) >= K.MIN_SCORED_SYLLABLES else NAN

    # --- O_adapt: onset vs nucleus after the adaptation loops (model units) ---
    o_adapt = NAN
    o_adapt_s: list[float] = []
    if with_adaptation and r is not None and enough:
        sel = imp > 0.0
        wb = imp[sel] / float(np.sum(imp[sel]))
        nuc_samples = np.concatenate(
            [np.arange(round(s.nucleus_start_s * sr), round(s.nucleus_end_s * sr) + 1) for s in sm.syllables]
        )
        nuc_samples = nuc_samples[(nuc_samples >= 0) & (nuc_samples < n)]

        def _adapted(sig: np.ndarray) -> tuple[np.ndarray, float]:
            ref_lvl = float(np.sqrt(np.mean(sig[nuc_samples] ** 2))) if nuc_samples.size else 1.0
            env, fs_env = adapted_envelopes(sig, sr, bank.center_hz[sel], ref_level=ref_lvl)
            return wb @ env, fs_env

        av, fs_e = _adapted(v_al)
        ar, _ = _adapted(r)
        for syl in sm.syllables:
            a0 = round((syl.onset_s - K.ONSET_PRE_S) * fs_e)
            a1 = round(syl.attack_end_s * fs_e)
            n0 = round(syl.nucleus_start_s * fs_e)
            n1 = round(syl.nucleus_end_s * fs_e) + 1
            if a0 < 0 or a1 <= a0 or n1 <= n0 or n1 > min(av.size, ar.size):
                continue
            o_adapt_s.append(
                float((np.mean(av[a0:a1]) - np.mean(av[n0:n1])) - (np.mean(ar[a0:a1]) - np.mean(ar[n0:n1])))
            )
        o_adapt = _med(o_adapt_s)

    a_med = float(np.median(a_arr)) if enough else NAN
    a_cv = cvar_low(a_arr) if enough else NAN
    metrics = PerceptualMetrics(
        n_syllables=int(a_arr.size),
        a_median_db=a_med,
        a_cvar_db=a_cv,
        a_spread_db=a_med - a_cv if enough else NAN,
        a_frac_below0=float(np.mean(a_arr < 0.0)) if enough else NAN,
        core_median_db=float(np.median(core_arr)) if enough else NAN,
        core_cvar_db=cvar_low(core_arr) if enough else NAN,
        core_frac_below0=float(np.mean(core_arr < 0.0)) if enough else NAN,
        c_median_db=_med(c_arr),
        c_cvar_db=cvar_low(c_arr) if c_arr.size >= K.MIN_SCORED_SYLLABLES else NAN,
        g_mean=float(np.mean(g_s)) if len(g_s) >= K.MIN_SCORED_SYLLABLES else NAN,
        g_cvar=cvar_low(np.asarray(g_s)) if len(g_s) >= K.MIN_SCORED_SYLLABLES else NAN,
        gw_mean=float(np.mean(gw_s)) if len(gw_s) >= K.MIN_SCORED_SYLLABLES else NAN,
        gw_cvar=cvar_low(np.asarray(gw_s)) if len(gw_s) >= K.MIN_SCORED_SYLLABLES else NAN,
        pl_median_db=_med(pl_s),
        pl_cvar_db=cvar_low(np.asarray(pl_s)) if len(pl_s) >= K.MIN_SCORED_SYLLABLES else NAN,
        o_bb_db=_med(o_bb),
        o_hf_db=_med(o_hf),
        o_adapt_mu=o_adapt,
        k_att_hf_db=k_att,
        k_raw_db=k_raw,
        h_db=_med(h_s),
        h_delta_db=(_med(h_s) - _med(h_r)) if h_r else NAN,
        x_db=x_db,
        s_db=s_db,
        n_db=n_db,
        t_delta_erb=_med(t_s),
        r_decay_db_per_s=r_decay,
        f_floor_hz=f_floor,
        f_cross_hz=f_cross,
        f_core_hi_hz=f_core_hi,
        f_sib_lo_hz=f_sib_lo,
        lag_samples=lag,
    )
    detail = {
        "a_s": a_arr,
        "core_s": core_arr,
        "c_s": c_arr,
        "g_s": np.asarray(g_s),
        "gw_s": np.asarray(gw_s),
        "pl_s": np.asarray(pl_s),
        "o_bb_s": np.asarray(o_bb),
        "o_adapt_s": np.asarray(o_adapt_s),
        "h_s": np.asarray(h_s),
        "onset_s": np.asarray([s.onset_s for s in sm.syllables]),
    }
    return metrics, detail


def audibility_loss_fn(
    vocal: np.ndarray,
    backing: np.ndarray,
    extra: np.ndarray,
    sr: int,
    *,
    raw_vocal: np.ndarray,
    syl_map: SyllableMap | None = None,
):  # type: ignore[no-untyped-def]
    """``loss(gain_db)``: drop of the median vowel-nucleus audibility A (as in ``a_median_db``) when the
    extra masker ``extra`` (e.g. the harmony bus), scaled by ``gain_db``, joins the backing.

    Maskers add in power in each ERB band (uncorrelated sources), so one analysis pass serves every gain.
    """
    v, b, h, r = _mono(vocal), _mono(backing), _mono(extra), _mono(raw_vocal)
    n = min(v.size, b.size, h.size, r.size)
    v, b, h, r = v[:n], b[:n], h[:n], r[:n]
    sm = syl_map or segment_syllables(r, sr)
    lag = int(align_signal_lag(r, v, sr))
    freqs, times, pv = stft_power(shift_aligned(v, lag), sr)
    bank = build_erb_bank(freqs, sr)
    ev = band_excitation(pv, bank)
    eb = band_excitation(stft_power(shift_aligned(b, lag), sr)[2], bank)
    eh = band_excitation(stft_power(shift_aligned(h, lag), sr)[2], bank)
    n_f = min(ev.shape[1], times.size, sm.frame_times_s.size)
    nuclei = []
    for syl in sm.syllables:
        idx = _frame_idx(times[:n_f], syl.nucleus_start_s, syl.nucleus_end_s)
        idx = idx[idx < n_f]
        if idx.size:
            nuclei.append((np.mean(ev[:, idx], axis=1), np.mean(eb[:, idx], axis=1), np.mean(eh[:, idx], axis=1)))
    imp = bank.importance

    def _a(power_gain: float) -> float:
        if len(nuclei) < K.MIN_SCORED_SYLLABLES:
            return NAN
        return float(np.median([_weighted_snr(nv, nb + power_gain * nh, imp) for nv, nb, nh in nuclei]))

    a_alone = _a(0.0)

    def loss(gain_db: float) -> float:
        return a_alone - _a(10.0 ** (gain_db / 10.0))

    return loss


def measure_perceptual(
    vocal: np.ndarray,
    backing: np.ndarray,
    sr: int,
    *,
    raw_vocal: np.ndarray | None = None,
    syl_map: SyllableMap | None = None,
    with_adaptation: bool = True,
) -> PerceptualMetrics:
    return measure_perceptual_detailed(
        vocal, backing, sr, raw_vocal=raw_vocal, syl_map=syl_map, with_adaptation=with_adaptation
    )[0]


def sibilance_frames(vocal: np.ndarray, backing: np.ndarray, sr: int) -> dict[str, Any]:
    """Frames and bands that define the sibilant excess S of ``vocal`` against ``backing``.

    Returns S (dB, NaN when not measurable) plus the masks needed to measure a de-esser's action on
    exactly those frames (``hf_reduction_db``): sibilant, voiced, and consonant-attack frames (the
    attack windows of the syllable map, which must keep their HF: M4 blind test, demon's shot).
    """
    v = _mono(vocal)
    b = _mono(backing)
    n = min(v.size, b.size)
    freqs, times, pv = stft_power(v[:n], sr)
    pb = stft_power(b[:n], sr)[2]
    bank = build_erb_bank(freqs, sr)
    ev = band_excitation(pv, bank)
    eb = band_excitation(pb, bank)
    lvl = to_db(bank.importance @ ev)
    active = lvl > activity_threshold_db(lvl)
    _f_cross, f_core_hi = sii_core_edges_hz()
    sib = _sibilant_mask(ev, bank, active, f_core_hi)
    voiced = active & ~sib
    f_sib_lo = sibilant_low_edge_hz(ev, bank, sib, f_core_hi)
    hf = bank.center_hz >= f_sib_lo
    s_db = NAN
    if int(np.count_nonzero(sib)) >= K.SIBILANT_MIN_FRAMES and int(np.count_nonzero(voiced)) >= K.SIBILANT_MIN_FRAMES:
        hv = to_db(np.sum(ev[hf], axis=0))
        hb = to_db(np.sum(eb[hf], axis=0))
        own_p90 = float(np.percentile(hv[voiced], K.PERCENT_SCALE - K.ROBUST_LOW_PERCENTILE))
        s_db = float(np.median(np.maximum(np.minimum(hv[sib] - own_p90, hv[sib] - hb[sib]), 0.0)))
    attack = np.zeros(times.size, dtype=bool)
    for syl in segment_syllables(v[:n], sr).syllables:
        attack |= (times >= syl.onset_s - K.ONSET_PRE_S) & (times < syl.attack_end_s)
    return {
        "s_db": s_db,
        "sib": sib,
        "voiced": voiced,
        "attack": attack,
        "hf_bands": hf,
        "bank": bank,
        "f_sib_lo_hz": f_sib_lo,
    }


def hf_reduction_db(
    x_in: np.ndarray, x_out: np.ndarray, sr: int, frames: dict[str, Any]
) -> tuple[float, float, float]:
    """Mean HF (>= f_sib_lo) level drop on sibilant, voiced and consonant-attack frames, ``x_in`` -> ``x_out``."""
    bank: ErbBank = frames["bank"]
    hf = frames["hf_bands"]
    e_in = band_excitation(stft_power(_mono(x_in), sr)[2], bank)
    e_out = band_excitation(stft_power(_mono(x_out), sr)[2], bank)
    m = min(e_in.shape[1], e_out.shape[1], frames["sib"].size)
    d = to_db(np.sum(e_in[hf][:, :m], axis=0)) - to_db(np.sum(e_out[hf][:, :m], axis=0))
    sib = frames["sib"][:m]
    voi = frames["voiced"][:m]
    att = frames["attack"][:m]
    return (
        float(np.mean(d[sib])) if np.any(sib) else NAN,
        float(np.mean(d[voi])) if np.any(voi) else NAN,
        float(np.mean(d[att])) if np.any(att) else NAN,
    )
