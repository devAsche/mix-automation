"""Plays an exported Studio One ``.song`` from the file alone, to check it against the Python render.

Nothing here uses the exporter's data: tracks, buses, sends, faders, volume lanes, inserts and presets are read back
from the zip. Plugins are stand-ins (``FakePlugin``) whose parameters travel through the real ``.vstpreset`` container,
so a wrong slot order, level, send, pan law or lane changes the sound. What it cannot show: how Studio One itself or the
real plugins behave.

Studio One rules used (docs/V11_2_M4_BASE.md 5.7): a centred mono channel feeds each side of a stereo channel, send or
sidechain at -3.01 dB, a stereo channel passes at 0 dB; sends and sidechain keys are taken after the fader; a volume lane
in read mode replaces the fader.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, ClassVar
from urllib.parse import unquote, urlparse

import numpy as np
import soundfile as sf
from scipy import signal

from mix_automation.v8 import s1_preset as sp
from mix_automation.v9.s1_automation import S1_NATIVE_COMP_CID, decode_envelopex
from mix_automation.v11_2 import constants as K
from mix_automation.v11_2.twins import s1_compressor_twin

PAN = 10.0 ** (K.S1_MONO_TO_STEREO_PAN_DB / 20.0)


# ------------------------------------------------------------------ stand-in plugins
class _Param:
    valid_values = None
    min_value = -60.0
    max_value = 60.0


class _Params(dict):
    """Accepts every parameter name except the listed ones (e.g. C1 has ``makeup``, not ``gain``)."""

    def __init__(self, missing: frozenset[str]) -> None:
        super().__init__()
        self._missing = missing

    def __contains__(self, key: object) -> bool:
        return key not in self._missing

    def __getitem__(self, key: str) -> _Param:
        return _Param()


_MISSING = {"waves_c1": {"gain"}, "waves_rcomp": {"makeup"}, "wave_breaker": set()}


class FakePlugin:
    loads: ClassVar[list[str]] = []

    def __init__(self, key: str) -> None:
        object.__setattr__(self, "key", key.removesuffix("_mono"))
        object.__setattr__(self, "values", {})
        object.__setattr__(self, "parameters", _Params(frozenset(_MISSING.get(self.key, set()))))
        FakePlugin.loads.append(key)

    def __getattr__(self, name: str) -> Any:
        if name.startswith("__"):
            raise AttributeError(name)
        return self.values.get(name, 0.0)

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "raw_state":
            object.__setattr__(self, "values", json.loads(bytes(value))["values"])
        else:
            self.values[name] = value

    @property
    def raw_state(self) -> bytes:
        return json.dumps({"key": self.key, "values": self.values}).encode()

    def reset(self) -> None:
        pass

    def __call__(self, audio: np.ndarray, sr: int, reset: bool = True) -> np.ndarray:
        return fake_dsp(self.key, self.values, np.atleast_2d(np.asarray(audio, dtype=np.float64)), sr).astype(np.float32)


def _compress(x: np.ndarray, sr: int, thr_db: float, ratio: float, gain_db: float) -> np.ndarray:
    b, a = signal.butter(1, 12.0, fs=sr)
    env = np.sqrt(np.maximum(signal.lfilter(b, a, np.max(x**2, axis=0)), 1e-16))
    over = np.maximum(20.0 * np.log10(env) - thr_db, 0.0)
    return x * 10.0 ** ((gain_db - over * (1.0 - 1.0 / max(ratio, 1.0))) / 20.0)


def _persistent_q(v: dict[str, Any], x: np.ndarray, sr: int) -> np.ndarray:
    for i in range(1, 19):
        p = f"band_{i}_"
        if not v.get(p + "enabled"):
            continue
        fc, kind = float(v[p + "frequency"]), v[p + "type"]
        if kind in ("Highpass", "Lowpass"):
            sos = signal.butter(round(float(v[p + "slope"]) / 6.0), fc, "highpass" if kind == "Highpass" else "lowpass", fs=sr, output="sos")
            x = signal.sosfilt(sos, x)
        elif float(v.get(p + "gain", 0.0)) != 0.0:
            b, a = signal.iirpeak(fc, 1.5, fs=sr)
            x = x + (10.0 ** (float(v[p + "gain"]) / 20.0) - 1.0) * signal.lfilter(b, a, x)
    return x


def _reverb(x: np.ndarray, sr: int, seed: int, decay_s: float) -> np.ndarray:
    n = round(min(max(decay_s, 0.1), 1.0) * sr)
    ir = np.random.default_rng(seed).normal(size=(2, n)) * np.exp(-6.9 * np.arange(n) / n) / np.sqrt(n)
    return np.stack([signal.fftconvolve(x[min(c, len(x) - 1)], ir[c])[: x.shape[1]] for c in range(2)])


def fake_dsp(key: str, v: dict[str, Any], x: np.ndarray, sr: int) -> np.ndarray:
    if key == "persistent_q":
        return _persistent_q(v, x, sr)
    if key in ("waves_rcomp", "waves_c1"):
        return _compress(x, sr, float(v.get("threshold", 0.0)), float(v.get("ratio", 1.0)), float(v.get("gain", 0.0)) + float(v.get("makeup", 0.0)))
    if key == "uad_la2a":
        return _compress(x, sr, -0.5 * float(v.get("peak_reduct", 0)), 3.0, float(v.get("gain", 35)) - 35.0)
    if key == "vca_compressor":
        wet = _compress(x, sr, float(v.get("compression_db", 10.0)), float(v.get("ratio", 2.0)), float(v.get("output_db", 0.0)))
        mix = float(v.get("dry_wet_wet", 100.0)) / 100.0
        return mix * wet + (1.0 - mix) * x
    if key == "saturation_knob":
        k = 1.0 + float(v.get("saturation", 0.0))
        return np.tanh(k * x) / k
    if key == "slick_eq":
        k = 10.0 ** (float(v.get("out_drive_db", 0.0)) / 20.0)
        return np.tanh(k * x) / k
    if key in ("phoenix_verb", "exponential_r2", "rev_plate_140", "waves_h_delay", "khs_dual_delay"):
        return _reverb(x, sr, len(key), float(v.get("rvb_time", 0.4)))
    if key == "waves_doubler2":
        g = 10.0 ** (float(v.get("voice1_gain", -60.0)) / 20.0)
        return x + g * np.stack([np.roll(x[0], 400), np.roll(x[-1], 700)])
    if key == "wave_breaker":
        return 0.9 * np.tanh(x * 10.0 ** (float(v.get("drive_db", 0.0)) / 20.0) / 0.9)
    return x  # soothe2, rx10_deess: transparent


def install_fakes(monkeypatch: Any) -> None:
    """Route plugin loading and preset capture through the stand-ins."""
    from mix_automation.io.song_builder import create_vstpreset_bytes
    from mix_automation.v8 import chain as v8_chain

    FakePlugin.loads.clear()
    monkeypatch.setattr(v8_chain, "load_stage_plugin", lambda spec: (FakePlugin(spec.key), {"key": spec.key}))
    monkeypatch.setattr(sp, "vstpreset_from_plugin", lambda plug, class_id: create_vstpreset_bytes(class_id, plug.raw_state, b""))


# ------------------------------------------------------------------ the .song
def _child(el: Any, xid: str) -> Any:
    return next((e for e in el if e.get(sp.XID) == xid), None)


class SongPlayer:
    """``bus_input(label)`` / ``output(label)`` give the signal entering a channel / leaving its fader."""

    def __init__(self, song: Path, *, lane_law: str = "db") -> None:
        self.members = sp.read_song_members(song)
        self.lane_law = lane_law
        mixer = sp.parse_s1_xml(self.members["Devices/audiomixer.xml"])
        songx = sp.parse_s1_xml(self.members["Song/song.xml"])
        pool = sp.parse_s1_xml(self.members["Song/mediapool.xml"])
        self.spb = float(re.search(r'<TempoMapSegment [^>]*?tempo="([^"]+)"', self.members["Song/song.xml"].decode("utf-8-sig")).group(1))
        self.channels = {_child(c, "uniqueID").get("uid"): c for c in mixer.iter() if c.tag.endswith("Channel") and c.tag != "AudioInputChannel"}
        self.by_label = {c.get("label"): u for u, c in self.channels.items()}
        clips = {}
        for c in pool.iter("AudioClip"):
            clips[c.get("mediaID")] = Path(unquote(urlparse(_child(c, "path").get("url")).path).lstrip("/"))
        self.wav: dict[str, Path] = {}
        for t in songx.iter("MediaTrack"):
            self.wav[_child(t, "channelID").get("uid")] = clips[next(t.iter("AudioEvent")).get("clipID")]
        self.lanes: dict[str, list[tuple[float, float]]] = {}
        for r in songx.iter("AutomationRegion"):
            m = re.fullmatch(r"param:///AudioMixer/(\{[^}]+\})/volume", r.get("identity") or "")
            if m:
                url = next(u.get("url") for u in r.iter("Url")).removeprefix("media:///")
                self.lanes[m.group(1)] = [(b * self.spb, g) for b, g in decode_envelopex(self.members[url])]
        infos = [sf.info(str(p)) for p in self.wav.values()]
        self.sr, self.n = infos[0].samplerate, max(i.frames for i in infos)
        self._out: dict[str, np.ndarray] = {}

    def _stereo(self, uid: str) -> bool:
        return _child(self.channels[uid], "speakerType").get("type") == "Stereo"

    def _fader(self, uid: str) -> np.ndarray | float:
        ch = self.channels[uid]
        lane = self.lanes.get(uid)
        if _child(ch, "Automation").get("mode") != "1" or not lane:
            return float(ch.get("gain"))
        t, g = np.asarray(lane).T
        ts = np.arange(self.n) / self.sr
        if self.lane_law == "db":
            return 10.0 ** (np.interp(ts, t, g) / 20.0)
        return np.interp(ts, t, 10.0 ** (g / 20.0))

    def _feeds(self, port: str) -> np.ndarray:
        """Sum of everything connected to ``port`` ("<uid>/Input" or "<device uid>/AudioInput01"), as 2 channels."""
        total = np.zeros((2, self.n))
        for uid, ch in self.channels.items():
            to = _child(ch, "destination")
            if to is not None and to.get("objectID") == port and ch.get("mute") != "1":
                total += self._to_stereo(uid)
            for s in _child(ch, "Sends") if _child(ch, "Sends") is not None else ():
                d = _child(s, "destination")
                if d is not None and d.get("objectID") == port and ch.get("mute") != "1":
                    total += float(s.get("level")) * self._to_stereo(uid)
        return total

    def _to_stereo(self, uid: str) -> np.ndarray:
        y = self._output(uid)
        return y if self._stereo(uid) else np.stack([y[0] * PAN, y[0] * PAN])

    def _insert(self, fx: Any, x: np.ndarray) -> np.ndarray:
        data = self.members[_child(fx, "presetPath").get("text")]
        if _child(fx, "deviceClassID").get("uid") == S1_NATIVE_COMP_CID:
            key = np.mean(self._feeds(_child(_child(fx, "deviceData"), "uniqueID").get("uid") + "/AudioInput01"), axis=0)
            p = next(e for e in sp.parse_s1_xml(data).iter() if e.get("threshold") is not None)
            return s1_compressor_twin(
                x, key, self.sr, threshold_db=float(p.get("threshold")), ratio=1.0 / float(p.get("ratio")),
                attack_s=float(p.get("attack")), release_s=float(p.get("release")), knee_db=float(p.get("knee")),
            ).astype(np.float64)
        state = json.loads(sp.parse_vstpreset(data)["chunks"]["Comp"])
        return fake_dsp(state["key"], state["values"], x.astype(np.float32).astype(np.float64), self.sr)

    def _input(self, uid: str) -> np.ndarray:
        if uid not in self.wav:
            return self._feeds(f"{uid}/Input")
        a, _ = sf.read(str(self.wav[uid]), always_2d=True)
        a = np.pad(a.T, ((0, 0), (0, self.n - a.shape[0])))
        return a if self._stereo(uid) else a[:1]

    def _output(self, uid: str) -> np.ndarray:
        if uid not in self._out:
            x = self._input(uid)
            for fx in _child(self.channels[uid], "Inserts"):
                if re.fullmatch(r"FX\d+", fx.get("name") or ""):
                    x = self._insert(fx, x)
            self._out[uid] = x * self._fader(uid)
        return self._out[uid]

    def bus_input(self, label: str) -> np.ndarray:
        return self._input(self.by_label[label])

    def output(self, label: str) -> np.ndarray:
        return self._output(self.by_label[label])


def null_db(ref: np.ndarray, got: np.ndarray) -> float:
    n = min(ref.shape[-1], got.shape[-1])
    a, b = np.asarray(ref, dtype=np.float64)[..., :n], np.asarray(got, dtype=np.float64)[..., :n]
    return float(10.0 * np.log10(np.mean((a - b) ** 2) / np.mean(a**2) + 1e-20))
