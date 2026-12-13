"""Microphone capture, earcons and cancellable playback."""

import threading

import numpy as np
import sounddevice as sd

SAMPLE_RATE = 16_000


def find_device(spec, kind: str) -> int | None:
    """Resolve a device index or name substring from config. None/"" means the system default."""
    if spec in (None, ""):
        if sd.default.device[0 if kind == "input" else 1] < 0:
            raise RuntimeError(f"No default {kind} device. Set audio.{kind}_device in config.toml (see --list-devices).")
        return None
    if isinstance(spec, int):
        return spec
    channels = "max_input_channels" if kind == "input" else "max_output_channels"
    for i, dev in enumerate(sd.query_devices()):
        if spec.lower() in dev["name"].lower() and dev[channels] > 0:
            return i
    raise RuntimeError(f"No {kind} device matching {spec!r} (see --list-devices).")


def configure(cfg: dict) -> None:
    sd.default.device = (find_device(cfg.get("input_device"), "input"), find_device(cfg.get("output_device"), "output"))


def list_devices() -> None:
    for i, dev in enumerate(sd.query_devices()):
        api = sd.query_hostapis(dev["hostapi"])["name"]
        print(f"{i:3}  in={dev['max_input_channels']} out={dev['max_output_channels']}  {dev['name']}  [{api}]")


class Recorder:
    def __init__(self):
        self._chunks: list[np.ndarray] = []
        self._stream: sd.InputStream | None = None
        self._rate = SAMPLE_RATE

    def start(self) -> None:
        self._chunks = []
        # Not every driver (e.g. WDM-KS) accepts 16 kHz; record natively and resample on stop.
        self._rate = int(sd.query_devices(sd.default.device[0], "input")["default_samplerate"])
        self._stream = sd.InputStream(samplerate=self._rate, channels=1, dtype="float32", callback=self._callback)
        self._stream.start()

    def _callback(self, indata, frames, time_info, status) -> None:
        self._chunks.append(indata[:, 0].copy())

    def stop(self) -> np.ndarray:
        if self._stream:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        samples = np.concatenate(self._chunks) if self._chunks else np.zeros(0, dtype=np.float32)
        return resample(samples, self._rate, SAMPLE_RATE)


def resample(samples: np.ndarray, src: int, dst: int) -> np.ndarray:
    if src == dst or samples.size == 0:
        return samples
    positions = np.arange(0, samples.size, src / dst)
    return np.interp(positions, np.arange(samples.size), samples).astype(np.float32)


class Player:
    """Plays one clip at a time; stop() interrupts immediately (barge-in)."""

    def __init__(self):
        self._stopped = threading.Event()

    def play(self, samples: np.ndarray, sample_rate: int) -> bool:
        """Blocks until done. Returns False if interrupted."""
        if self._stopped.is_set():
            return False
        sd.play(samples, sample_rate)
        stream = sd.get_stream()
        while stream.active:
            if self._stopped.wait(0.05):
                sd.stop()
                return False
        return True

    def stop(self) -> None:
        self._stopped.set()
        sd.stop()

    def reset(self) -> None:
        self._stopped.clear()


def _tone(freqs: list[float], dur: float = 0.07, rate: int = 24_000) -> np.ndarray:
    parts = []
    for f in freqs:
        t = np.linspace(0, dur, int(rate * dur), endpoint=False)
        envelope = np.minimum(1, np.minimum(t, dur - t) / 0.01)
        parts.append(0.2 * np.sin(2 * np.pi * f * t) * envelope)
    return np.concatenate(parts).astype(np.float32)


EARCON_START = _tone([660, 880])
EARCON_STOP = _tone([880, 660])
EARCON_ERROR = _tone([300, 220], dur=0.12)


def earcon(samples: np.ndarray) -> None:
    sd.play(samples, 24_000)
