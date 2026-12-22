"""Track record of every measurement against the ear ledger (docs/evaluations/ear_ledger.jsonl).

For each judged pair: did the measurement point to the version the user liked, and to the one the memo calls clearer?
"Luck" is the best score that the whole set of measurements reaches when the answers are shuffled at random.
Many judged pairs hardly differ at all, so the named metrics are also counted with differences below 0.5 dB set aside.

    metric_record.py            compute what is missing, print the tables (GPU for the ruler and Audiobox)
"""

from __future__ import annotations

import json

import numpy as np
import soundfile as sf
from common import ROOT, db, inst_gain_db, k_power, load_json, save_json, sung_mask, vocal_pairs
from lyric_clarity import score, transcribe

# Directions fixed before looking (docs/V11_2_M0_METRICS.md); +1 = more is expected to win / to be clearer.
NAMED = {
    "O onset protrusion, adaptation": ("m_o_adapt_mu", -1), "O onset protrusion, broadband": ("m_o_bb_db", -1),
    "X low-mid excess": ("m_x_db", -1), "N rest noise": ("m_n_db", -1), "H envelope hold": ("m_h_db", -1),
    "PL partial loudness": ("m_pl_median_db", 1), "A audibility, lowest 15 %": ("m_a_cvar_db", 1),
    "K consonant presence": ("m_k_att_hf_db", 1), "G glimpses": ("m_g_mean", 1), "C consonant audibility": ("m_c_cvar_db", 1),
    "S sibilance": ("m_s_db", -1), "T timbre wobble": ("m_t_delta_erb", -1), "old distance score": ("l_composite_distance_score", -1),
    "voice minus backing (K)": ("p_k_vi", 1), "Audiobox PQ": ("x_mix_PQ", 1), "lyric clarity ruler": ("w_clarity", 1),
}
IN_DB = {"m_o_bb_db", "m_x_db", "m_n_db", "m_h_db", "m_pl_median_db", "m_a_cvar_db", "m_k_att_hf_db", "m_c_cvar_db", "m_s_db", "p_k_vi"}
JND_DB = 0.5  # broadband level difference limen (JND_LEVEL_DB of the v11_2 ledger)
# K was designed after looking at these five judgements (docs/V11_2_M4_BASE.md 5.6), so they say nothing about it.
K_MADE_FROM = {"エバ/v11.0-v11.1", "エバ/v11.0-M4", "snow mile/v11.0-M4", "snow mile/M4-M4.1", "demon's shot/v11.0-M4"}
NOT_A_SCORE = {"m_r_decay_db_per_s", "m_n_syllables", "m_k_raw_db", "m_f_sib_lo_hz", "m_f_floor_hz", "m_f_cross_hz", "m_f_core_hi_hz", "m_lag_samples"}
BANDS = (127, 253, 502, 997, 1980, 3960, 7920, 13387)


def _physical(v: np.ndarray, b: np.ndarray, sr: int, sm) -> dict[str, float]:  # type: ignore[no-untyped-def]
    """Plain descriptors of the vocal bus against the backing (both at mix level, 2xN)."""
    from scipy import signal

    vm, bm, n = v.mean(axis=0), b.mean(axis=0), v.shape[1]
    act = sung_mask(sm, n, sr)
    pv, pb = k_power(v, sr), k_power(b, sr)
    out = {"p_k_vi": float(db(pv[act].mean()) - db(pb[act].mean()))}
    lev = {}
    for f0 in BANDS:
        sos = signal.butter(4, [f0 / 2**0.5, min(f0 * 2**0.5, 0.98 * sr / 2)], btype="bandpass", fs=sr, output="sos")
        ev, eb = (float(np.mean(signal.sosfiltfilt(sos, x)[act] ** 2)) for x in (vm, bm))
        lev[f0] = float(db(ev))
        out[f"p_vi_{f0}"] = float(db(ev) - db(eb))
    out["p_tilt"] = float(np.mean([lev[1980], lev[3960]]) - np.mean([lev[253], lev[502]]))
    out["p_air"] = float(lev[7920] - np.mean([lev[997], lev[1980]]))
    nuc = [(round(s.nucleus_start_s * sr), min(n, round(s.nucleus_end_s * sr))) for s in sm.syllables]
    lv = np.array([(db(pv[i:j].mean()), db(pb[i:j].mean())) for i, j in nuc if j - i > 64])
    vi = lv[:, 0] - lv[:, 1]
    k = max(1, int(0.15 * vi.size))
    out |= {"p_syl_sd": float(lv[:, 0].std()), "p_syl_vi_sd": float(vi.std()), "p_syl_vi_low15": float(np.sort(vi)[:k].mean()),
            "p_word_jump": float(np.abs(np.diff(lv[:, 0])).mean()), "p_word_vi_jump": float(np.abs(np.diff(vi)).mean())}
    side, mid = (v[0] - v[1]) / 2, (v[0] + v[1]) / 2
    out["p_side_mid"] = float(db(np.mean(side**2)) - db(np.mean(mid**2)))
    return out


def _audiobox():  # type: ignore[no-untyped-def]
    import torch
    from audiobox_aesthetics.infer import initialize_predictor

    p = initialize_predictor()

    def run(x: np.ndarray, sr: int, tag: str) -> dict[str, float]:
        w = 10 * sr
        rows = [{"path": torch.tensor(x[:, i: i + w], dtype=torch.float32), "sample_rate": sr} for i in range(0, max(1, x.shape[1] - w + 1), 5 * sr)]
        r = p.forward(rows)
        return {f"x_{tag}_{k}": float(np.mean([a[k] for a in r])) for k in r[0]}

    return run


def features() -> dict[str, dict]:
    from mix_automation.v11_2.perceptual import measure_perceptual
    from mix_automation.v11_2.syllables import segment_syllables

    cache = load_json("features.json")
    songs: dict[str, tuple] = {}
    box = None
    for p in vocal_pairs():
        for side in ("a", "b"):
            key = p[side]
            if key in cache:
                continue
            if p["song"] not in songs:
                # The exact input of the judged slice. data/raw/demon's shot has held a second take since 2026-12-19,
                # so the raw folder no longer gives the vocal that was judged.
                stems = ROOT / "data/outputs_v11/verify_v11_2_m4" / p["song"] / "v11_2_base/s1_stems"
                x, sr = sf.read(stems / "Vocal_Lead_Staged.wav")
                inst = sf.read(stems / "Inst_Raw.wav", always_2d=True)[0].T
                songs[p["song"]] = (x, inst, sr, segment_syllables(x, sr), transcribe(x, sr))
            lead, inst, sr, sm, ref = songs[p["song"]]
            d = ROOT / key
            rep = json.loads((d / "v11_report.json").read_text(encoding="utf-8"))
            vb = sf.read(next(d.glob("*_v11_vocal_bus.wav")), always_2d=True)[0].T
            mix = sf.read(next(d.glob("*listen*.wav")), always_2d=True)[0].T
            n = min(vb.shape[1], lead.size, inst.shape[1])
            back = inst[:, :n] * 10 ** (inst_gain_db(rep) / 20)
            m = measure_perceptual(vb[:, :n], back, sr, raw_vocal=lead[:n], syl_map=sm).to_dict()
            f = {f"m_{k}": v for k, v in m.items() if f"m_{k}" not in NOT_A_SCORE} | _physical(vb[:, :n], back, sr, sm)
            f |= {f"l_{k}": float(v) for k, v in (rep.get("distance") or {}).items() if isinstance(v, (int, float))}
            tok = score(mix, sr, ref)
            box = box or _audiobox()
            f |= {"w_clarity": float(tok.mean()), "_tokens": tok.tolist()} | box(mix, sr, "mix")
            f |= box(vb / np.sqrt(np.mean(vb**2)) * 0.05, sr, "voice")
            cache[key] = f
            save_json("features.json", cache)
            print("measured", p["id"], side, flush=True)
    return cache


def _table(rows: list[tuple[str, str, int]], feats: dict, label: str, rng: np.random.Generator) -> None:
    """rows: (a, b, +1 if a is the answer else -1)."""
    names = [k for k in next(iter(feats.values())) if not k.startswith("_")]
    sign = np.array([r[2] for r in rows])
    d = np.array([[np.sign(np.nan_to_num(feats[a].get(k, np.nan) - feats[b].get(k, np.nan))) for a, b, _ in rows] for k in names])
    ok = np.count_nonzero(d, axis=1) >= 0.8 * len(rows)
    names, d = [n for n, o in zip(names, ok, strict=True) if o], d[ok]
    n = len(rows)
    hits = (d * sign).sum(axis=1) / 2 + n / 2  # a tie of the measurement counts half
    best = np.maximum(hits, n - hits)
    luck = np.array([np.abs((d * rng.choice([-1, 1], size=n)).sum(axis=1) / 2).max() + n / 2 for _ in range(20000)])
    print(f"\n{label}: {n} pairs, {len(names)} measurements. Best by luck alone: median {np.median(luck):.0f}, 1 time in 20 {np.percentile(luck, 95):.0f}")
    for i in np.argsort(best)[::-1][:5]:
        print(f"   {names[i]:28s} {'more' if hits[i] >= n / 2 else 'less'}  {best[i]:.1f}/{n}   as good by luck: {np.mean(luck >= best[i]):.0%}")


def main() -> None:
    feats, pairs, rng = features(), vocal_pairs(), np.random.default_rng(0)
    liked = [(p["a"], p["b"], 1 if p["liked"] == "a" else -1) for p in pairs if p["liked"] != "tie"]
    clear = [(p["a"], p["b"], 1 if p["says"]["clearer"] == "a" else -1) for p in pairs if p["says"]["clearer"]]
    _table(liked, feats, "Which one is liked", rng)
    _table(clear, feats, "Which one is clearer", rng)

    def record(rows: list, key: str, s: int, least: float = 0.0) -> str:
        d = [feats[a].get(key, np.nan) - feats[b].get(key, np.nan) for a, b, _ in rows]
        z = [(x, w) for x, (_, _, w) in zip(d, rows, strict=True) if np.isfinite(x) and abs(x) > least]
        hit = sum(np.sign(x) * s == w for x, w in z)
        return f"{hit}/{len(z)}" if least == 0 else f"{hit} right, {len(z) - hit} wrong, {len(rows) - len(z)} no difference"

    print(f"\n{'measurement':34s}{'expected':>9s}{'liked':>8s}{'clearer':>9s}   liked, counting only differences of {JND_DB} dB or more")
    for name, (key, s) in NAMED.items():
        audible = record(liked, key, s, JND_DB) if key in IN_DB else ""
        print(f"{name:34s}{'more' if s > 0 else 'less':>9s}{record(liked, key, s):>8s}{record(clear, key, s):>9s}   {audible}")

    def ruler(rows: list) -> str:
        """Hits, and hits among the pairs where the ruler itself sees a clear difference (|t| >= 2)."""
        res = []
        for a, b, w in rows:
            d = np.array(feats[a]["_tokens"]) - np.array(feats[b]["_tokens"])
            res.append((np.sign(d.mean()) == w, abs(d.mean() / (d.std(ddof=1) / np.sqrt(d.size))) >= 2))
        sure = [h for h, c in res if c]
        return f"{sum(h for h, _ in res)}/{len(res)} (where it is sure: {sum(sure)}/{len(sure)})"

    decided = [p for p in pairs if p["liked"] != "tie"]
    for label, own in (("the five pairs it was made from", True), ("all other pairs", False)):
        rows = [r for p, r in zip(decided, liked, strict=True) if (p["id"] in K_MADE_FROM) == own]
        print(f"K on {label}: {record(rows, 'm_k_att_hf_db', 1)} liked ({record(rows, 'm_k_att_hf_db', 1, JND_DB)})")

    cells = [abs(feats[a].get(k, np.nan) - feats[b].get(k, np.nan)) for a, b, _ in liked for k in IN_DB]
    print(f"\nDifferences of {JND_DB} dB or more: {np.mean(np.array(cells) > JND_DB):.0%} of all pairs x measurements in dB")

    for word in ("clearer", "nearer"):
        told = [p for p in pairs if p["says"][word] and p["liked"] != "tie"]
        print(f"\nThe version the memo calls {word} was the liked one in {sum(p['says'][word] == p['liked'] for p in told)} of {len(told)} pairs", end="")
    both = [p for p in pairs if p["says"]["clearer"] and p["says"]["nearer"]]
    print(f"\nclearer and nearer were the same version in {sum(p['says']['clearer'] == p['says']['nearer'] for p in both)} of {len(both)} pairs that name both")
    near = [(p[p["says"]["nearer"]], p["b" if p["says"]["nearer"] == "a" else "a"]) for p in pairs if p["says"]["nearer"]]
    print("voice level of the nearer version against the other, dB:", ", ".join(f"{x:+.1f}" for x in sorted(feats[n]["p_k_vi"] - feats[o]["p_k_vi"] for n, o in near)))

    level = [r for r in clear if abs(feats[r[0]]["p_k_vi"] - feats[r[1]]["p_k_vi"]) < JND_DB]
    print(f"\nlyric clarity ruler on 'clearer': {ruler(clear)}; with the voice level within {JND_DB} dB: {ruler(level)}")
    print(f"lyric clarity ruler on 'liked':   {ruler(liked)}")


if __name__ == "__main__":
    main()
