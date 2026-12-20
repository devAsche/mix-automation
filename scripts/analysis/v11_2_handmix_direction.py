"""Read the perceptual *direction* of a user's quick hand-tweak against the engine render (2mix only).

The hand-tweak is a sketch of how the user wants it to sound, not a parameter target. Only percepts
are compared; no plugin setting is read.

Method: both 2mixes contain the same staged off-vocal (Inst_Raw x the Inst fader). The master bus is
modelled as a time-varying broadband gain g(t) (VCA comp + limiter), estimated per frame by projecting
the mix onto the off-vocal below the vocal HPF. The vocal-as-heard (lead + harmonies + FX returns) is
then  V = mix / g - inst. The same estimate on the engine render is checked against the engine's real
vocal stems to show the estimation error.

usage: v11_2_handmix_direction.py <engine render dir> <user mixdown.wav>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

from mix_automation.v8 import dsp as v8_dsp
from mix_automation.v11.analyzer import align_signal_lag, shift_aligned
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.perceptual import measure_perceptual
from mix_automation.v11_2.syllables import segment_syllables

SR = 44100
LOW_HZ = 90.0       # projection band for g(t): below the vocal HPF
FRAME_S = 0.040
HOP_S = 0.010
BANDS = ((80, 250), (250, 500), (500, 1000), (1000, 2000), (2000, 4000), (4000, 8000), (8000, 16000))


def load(path: Path) -> np.ndarray:
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.T
    if sr != SR:
        g = np.gcd(sr, SR)
        x = signal.resample_poly(x, SR // g, sr // g, axis=-1)
    return x if x.shape[0] == 2 else np.vstack([x, x])


def frame_gain(mix: np.ndarray, inst: np.ndarray) -> np.ndarray:
    sos = signal.butter(4, LOW_HZ, btype="low", fs=SR, output="sos")
    m = signal.sosfiltfilt(sos, mix.sum(axis=0))
    i = signal.sosfiltfilt(sos, inst.sum(axis=0))
    win, hop = round(FRAME_S * SR), round(HOP_S * SR)
    n_f = 1 + (m.size - win) // hop
    idx = np.arange(win)[None, :] + hop * np.arange(n_f)[:, None]
    num = np.sum(m[idx] * i[idx], axis=1)
    den = np.sum(i[idx] ** 2, axis=1)
    ok = den > np.percentile(den, 20)
    g = np.where(ok, num / np.maximum(den, 1e-20), np.nan)
    t = (np.arange(n_f) * hop + win / 2) / SR
    g = np.interp(t, t[ok], g[ok])
    g = signal.medfilt(g, 5)
    return np.interp(np.arange(m.size) / SR, t, g)


def active_lufs(x: np.ndarray, mask: np.ndarray) -> float:
    kx = v8_dsp.k_weight(x.astype(np.float64), SR)
    return float(v8_dsp.lufs_ungated(float(np.sum(np.mean(kx[:, mask] ** 2, axis=1)))))


def band_db(x: np.ndarray, mask: np.ndarray) -> np.ndarray:
    f, p = signal.welch(x.mean(axis=0)[mask], SR, nperseg=8192)
    return np.asarray([10 * np.log10(np.sum(p[(f >= lo) & (f < hi)]) + 1e-20) for lo, hi in BANDS])


def describe(name: str, vox: np.ndarray, inst: np.ndarray, lead_raw: np.ndarray, sm, mask: np.ndarray) -> dict:
    m = measure_perceptual(vox, inst, SR, raw_vocal=lead_raw, syl_map=sm, with_adaptation=False)
    b = band_db(vox, mask)
    return {
        "name": name,
        "v_minus_inst_lu": active_lufs(vox, mask) - active_lufs(inst, mask),
        "a_median_db": m.a_median_db,
        "c_median_db": m.c_median_db,
        "k_att_hf_db": m.k_att_hf_db,
        "o_bb_db": m.o_bb_db,
        "x_db": m.x_db,
        "s_db": m.s_db,
        "n_db": m.n_db,
        "bands_rel_db": (b - np.log10(np.sum(10 ** (b / 10))) * 10).tolist(),
    }


def main() -> None:
    eng = Path(sys.argv[1])
    user_wav = Path(sys.argv[2])
    rep = json.loads((eng / "v11_report.json").read_text(encoding="utf-8"))
    stage = {s.get("stage"): s for s in rep["stage_log"] if s.get("stage")}
    song = rep["song_name"]
    e_mix = load(eng / f"{song}_v11_mix.wav")
    u_mix = load(user_wav)
    inst = load(eng / "s1_stems" / "Inst_Raw.wav") * 10 ** (stage["gain_staging"]["inst_in_gain_db"] / 20)
    lead_raw, _ = sf.read(eng / "s1_stems" / "Vocal_Lead_Staged.wav", dtype="float64")
    n = min(e_mix.shape[1], u_mix.shape[1], inst.shape[1], lead_raw.size)
    lag = align_signal_lag(e_mix.mean(axis=0)[:n], u_mix.mean(axis=0)[:n], SR, max_lag_ms=500.0)
    u_mix = shift_aligned(u_mix[:, :n], lag)
    e_mix, inst, lead_raw = e_mix[:, :n], inst[:, :n], lead_raw[:n]

    # engine truth: Vocal Bus + harmony lanes (fader x pan law), pre-master
    pan_g = 10 ** (K.S1_MONO_TO_STEREO_PAN_DB / 20)
    truth = load(eng / f"{song}_v11_vocal_bus.wav")[:, :n]
    for i, lane in enumerate((stage.get("harmony_lanes") or {}).get("lanes", []), start=1):
        h, _ = sf.read(eng / "s1_stems" / f"Harmony_{i:02d}.wav", dtype="float64", always_2d=True)
        h = h.T[:, :n]
        h = h if lane["stereo"] else np.vstack([h[0] * pan_g, h[0] * pan_g])
        truth[:, : h.shape[1]] += h * 10 ** (lane["fader_db"] / 20)

    sm = segment_syllables(lead_raw, SR)
    rms = np.sqrt(np.convolve(lead_raw**2, np.ones(4410) / 4410, mode="same"))
    act = 20 * np.log10(rms + 1e-12) > (20 * np.log10(np.percentile(rms, 99.5) + 1e-12) - 25)

    g_e, g_u = frame_gain(e_mix, inst), frame_gain(u_mix, inst)
    v_e = e_mix / g_e - inst
    v_u = u_mix / g_u - inst
    err = v_e - truth
    snr = 10 * np.log10(np.sum(truth[:, act] ** 2) / np.sum(err[:, act] ** 2))

    rows = [
        describe("engine (true stems)", truth, inst, lead_raw, sm, act),
        describe("engine (estimated)", v_e, inst, lead_raw, sm, act),
        describe("user hand-tweak (est.)", v_u, inst, lead_raw, sm, act),
    ]
    print(f"alignment lag user vs engine: {lag} samples; estimate check on engine: vocal SNR {snr:.1f} dB")
    print(f"mix loudness (vocal-active): engine {active_lufs(e_mix, act):.2f}  user {active_lufs(u_mix, act):.2f} LUFS")
    free = ~act
    free[: SR * 5] = False
    print(f"mix loudness (no vocal):     engine {active_lufs(e_mix, free):.2f}  user {active_lufs(u_mix, free):.2f} LUFS")
    print(f"master gain g (vocal-active median): engine {20*np.log10(np.median(g_e[act])):+.2f}  user {20*np.log10(np.median(g_u[act])):+.2f} dB")
    keys = ["v_minus_inst_lu", "a_median_db", "c_median_db", "k_att_hf_db", "o_bb_db", "x_db", "s_db", "n_db"]
    print(f"{'':26s}" + "".join(f"{k:>16s}" for k in keys))
    for r in rows:
        print(f"{r['name']:26s}" + "".join(f"{r[k]:16.2f}" for k in keys))
    print("vocal spectrum, band share rel. total (dB):", [f"{lo}-{hi}" for lo, hi in BANDS])
    for r in rows:
        print(f"{r['name']:26s}" + "".join(f"{v:8.2f}" for v in r["bands_rel_db"]))


if __name__ == "__main__":
    main()
