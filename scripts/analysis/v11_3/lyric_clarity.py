"""Lyric clarity ruler: how surely can the sung words be read out of the finished mix?

The lyrics are transcribed from the RAW lead; the finished mix is then scored by the log-likelihood Whisper gives to exactly
those words (teacher forcing). Differences are expressed in "fader dB": the plain vocal fader move with the same score,
read off a curve that is measured for every song (the score falls faster than it rises, so one slope would not do).

    lyric_clarity.py ref   "snow mile" ...     transcribe the raw leads (once per song)
    lyric_clarity.py moves "snow mile" ...     which kind of move changes clarity at a fixed voice-to-backing level

``moves`` needs full-length renders: compression_depth.py render <song> --only A_base B_M5
"""

from __future__ import annotations

import argparse

import numpy as np
from common import SONGS, WORK, k_power, load_json, ramped, save_json, sung_mask

JITTER_S = (0.0, 0.13, 0.29)  # the excerpt start is moved a little and the scores averaged (model noise)
FADER_DB = (-6.0, -4.0, -2.0, -1.0, 0.0, 1.0, 2.0, 4.0)
MIN_SEGMENT_LOGPROB = -0.7  # transcription lines below this are not used as reference lyrics
_MODELS: dict = {}


def model(size: str = "large-v3"):  # type: ignore[no-untyped-def]
    import torch  # noqa: F401  (loads the CUDA libraries ctranslate2 needs)
    from faster_whisper import WhisperModel

    if size not in _MODELS:
        _MODELS[size] = WhisperModel(size, device="cuda", compute_type="float16", local_files_only=True)
    return _MODELS[size]


def _to16k(x: np.ndarray, sr: int) -> np.ndarray:
    import librosa

    m = x if x.ndim == 1 else x.mean(axis=0)
    return librosa.resample(m.astype(np.float32), orig_sr=sr, target_sr=16000)


def transcribe(lead: np.ndarray, sr: int, language: str | None = None) -> dict:
    x = _to16k(lead, sr)
    x = x / (np.max(np.abs(x)) + 1e-9) * 0.7
    segs, info = model().transcribe(x, language=language, beam_size=5, word_timestamps=True, vad_filter=True,
                                    condition_on_previous_text=False, temperature=0.0)
    lines = [{"start": s.start, "end": s.end, "text": s.text, "lp": s.avg_logprob,
              "words": [(w.start, w.end, w.word, w.probability) for w in s.words]} for s in segs]
    return {"lang": info.language, "segments": lines}


def used_segments(ref: dict) -> list[dict]:
    """Whisper invents a "thanks for watching" line over silence; drop it and low-confidence lines."""
    return [s for s in ref["segments"] if s["lp"] > MIN_SEGMENT_LOGPROB and "視聴" not in s["text"] and s["end"] - s["start"] < 15]


def windows(ref: dict) -> list[tuple[float, float, str]]:
    out: list[tuple[float, float, str]] = []
    cur: list[dict] = []
    for s in [*used_segments(ref), None]:
        if cur and (s is None or s["end"] - cur[0]["start"] > 16.0 or s["start"] - cur[-1]["end"] > 3.0):
            out.append((cur[0]["start"], cur[-1]["end"], "".join(c["text"] for c in cur)))
            cur = []
        if s is not None:
            cur.append(s)
    return out


def _tokenizer(ref: dict, size: str):  # type: ignore[no-untyped-def]
    from faster_whisper.tokenizer import Tokenizer

    return Tokenizer(model(size).hf_tokenizer, True, task="transcribe", language=ref["lang"])


def token_lines(ref: dict, size: str = "large-v3") -> np.ndarray:
    """Index of the scored window (one or two lyric lines) each token belongs to."""
    tok = _tokenizer(ref, size)
    return np.concatenate([np.full(len(tok.encode(text.strip())), i) for i, (_, _, text) in enumerate(windows(ref))])


def score(mix: np.ndarray, sr: int, ref: dict, size: str = "large-v3") -> np.ndarray:
    """Log-probability of every lyric token given the mix (2xN or mono)."""
    from faster_whisper.audio import pad_or_trim

    m = model(size)
    x = _to16k(mix, sr)
    tok = _tokenizer(ref, size)
    out = []
    for t0, t1, text in windows(ref):
        ids = tok.encode(text.strip())
        acc = []
        for j in JITTER_S:
            f = m.feature_extractor(x[round(max(0.0, t0 - 0.4 - j) * 16000): round((t1 + 0.4) * 16000)])
            r = m.model.align(m.encode(pad_or_trim(f)), tok.sot_sequence, [ids], [f.shape[-1]], median_filter_width=7)[0]
            acc.append(np.log(np.maximum(np.asarray(r.text_token_probs, dtype=np.float64)[: len(ids)], 1e-8)))
        out.append(np.mean(np.stack(acc), axis=0))
    return np.concatenate(out)


def reference(song: str) -> dict:
    refs = load_json("lyrics_ref.json")
    if song not in refs:
        from mix_automation.v11.engine import load_song_audio_pair

        lead, _inst, sr, _ = load_song_audio_pair(SONGS[song])
        refs[song] = transcribe(lead, sr)
        save_json("lyrics_ref.json", refs)
    return refs[song]


def fader_curve(name: str, v: np.ndarray, b: np.ndarray, sr: int, ref: dict, size: str = "large-v3") -> list[float]:
    """Mean score at each FADER_DB move of the plain vocal fader (made monotone; kept in fader_curves.json)."""
    kept, key = load_json("fader_curves.json"), f"{name}/{size}"
    if key not in kept:
        s = [float(score(v * 10 ** (g / 20) + b, sr, ref, size).mean()) for g in FADER_DB]
        kept = load_json("fader_curves.json") | {key: np.maximum.accumulate(s).tolist()}
        save_json("fader_curves.json", kept)
    return kept[key]


def compare(tok: np.ndarray, base: np.ndarray, curve: list[float], line: np.ndarray) -> dict[str, float]:
    """Fader dB of ``tok`` against ``base`` (the mix the curve was measured on); the scale ends at -6 and +4 dB."""
    d = tok - base
    r = np.bincount(line, weights=d - d.mean())  # words of the same line are not independent observations
    k, se = max(1, int(0.15 * tok.size)), np.sqrt(np.sum(r**2) * r.size / max(1, r.size - 1)) / d.size
    at = {x: float(np.interp(base.mean() + d.mean() + x * se, curve, FADER_DB)) for x in (-1, 0, 1)}
    lost = np.sort(d)[::-1] if d.mean() > 0 else np.sort(d)
    return {"clarity": at[0], "se": (at[1] - at[-1]) / 2, "top15_share": float(lost[:k].sum() / d.sum()) if d.sum() else 0.0}


def _biquad(kind: str, f0: float, g: float, q: float, sr: int) -> np.ndarray:
    """RBJ peak / high-shelf section as an SOS row."""
    a, w = 10 ** (g / 40), 2 * np.pi * f0 / sr
    al, c = np.sin(w) / (2 * q), np.cos(w)
    if kind == "peak":
        n, d = [1 + al * a, -2 * c, 1 - al * a], [1 + al / a, -2 * c, 1 - al / a]
    else:
        s = 2 * np.sqrt(a) * al
        n = [a * ((a + 1) + (a - 1) * c + s), -2 * a * ((a - 1) + (a + 1) * c), a * ((a + 1) + (a - 1) * c - s)]
        d = [(a + 1) - (a - 1) * c + s, 2 * ((a - 1) - (a + 1) * c), (a + 1) - (a - 1) * c - s]
    return np.array([[n[0] / d[0], n[1] / d[0], n[2] / d[0], 1.0, d[1] / d[0], d[2] / d[0]]])


def moves(song: str, size: str) -> dict:
    from scipy import signal

    from mix_automation.v11_2.syllables import segment_syllables

    root = WORK / "compression" / song
    z, z0 = np.load(root / "B_M5.npz"), np.load(root / "A_base.npz")
    sr, ref = int(z["sr"]), reference(song)
    raw, v, b = z0["lead_chain_input"].astype(np.float64), z["vocal_bus"].astype(np.float64), z0["inst_final"].astype(np.float64)
    n = min(v.shape[1], b.shape[1], raw.size)
    v, b = v[:, :n], b[:, :n]
    sm = segment_syllables(raw[:n], sr)
    act = sung_mask(sm, n, sr)
    att = np.zeros(n)
    for s in sm.syllables:
        att[max(0, round((s.onset_s - 0.005) * sr)): round(s.attack_end_s * sr)] = 1.0
    att = ramped(att, sr, 6.0)
    p0 = k_power(v, sr)[act].mean()

    def same_level(x: np.ndarray) -> np.ndarray:
        return x * np.sqrt(p0 / k_power(x, sr)[act].mean())

    def eq(kind: str, f0: float, g: float, q: float) -> np.ndarray:
        return same_level(signal.sosfilt(_biquad(kind, f0, g, q, sr), v))

    bp = signal.butter(2, [1000, 4000], btype="bandpass", fs=sr, output="sos")
    dip = b + signal.sosfiltfilt(bp, b) * (10 ** (-1.5 / 20) - 1) * ramped(act.astype(float), sr, 60.0)
    variants = {
        "attacks -3 dB": (same_level(v * 10 ** (-3 * att / 20)), b),
        "attacks +3 dB": (same_level(v * 10 ** (3 * att / 20)), b),
        "low-mid (420 Hz) -3 dB": (eq("peak", 420, -3, 0.8), b),
        "low-mid (420 Hz) +3 dB": (eq("peak", 420, 3, 0.8), b),
        "2-4 kHz +2 dB": (eq("peak", 3000, 2, 0.8), b),
        "above 6 kHz +3 dB": (eq("shelf", 6000, 3, 0.7), b),
        "backing 1-4 kHz -1.5 dB under the voice": (v, dip),
    }
    base, curve = score(v + b, sr, ref, size), fader_curve(f"{song}/B_M5", v, b, sr, ref, size)
    line = token_lines(ref, size)
    out = {k: compare(score(x + y, sr, ref, size), base, curve, line) for k, (x, y) in variants.items()}
    print(f"\n{song} ({base.size} tokens, Whisper {size}), fader dB at the same voice level")
    for k, r in out.items():
        print(f"  {k:42s} {r['clarity']:+5.2f} +- {r['se']:.2f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("what", choices=("ref", "moves"))
    ap.add_argument("songs", nargs="+", choices=list(SONGS))
    ap.add_argument("--model", default="large-v3", choices=("large-v3", "small"))
    a = ap.parse_args()
    for song in a.songs:
        if a.what == "ref":
            r = reference(song)
            print(song, r["lang"], len(used_segments(r)), "lines")
        else:
            res = load_json(f"moves_{a.model}.json")
            res[song] = moves(song, a.model)
            save_json(f"moves_{a.model}.json", res)


if __name__ == "__main__":
    main()
