"""Hands-free listening: an always-on mic split into utterances by Silero VAD, plus wake-phrase matching."""

import collections
import logging
import queue
import re
import threading
import time
from typing import Callable

import numpy as np
import sounddevice as sd
from rapidfuzz import fuzz

from . import audio

log = logging.getLogger(__name__)

CHUNK = 512  # Silero's window at 16 kHz (32 ms)
CONTEXT = 64


class VAD:
    """Streaming wrapper around the Silero model bundled with faster-whisper."""

    def __init__(self):
        from faster_whisper.vad import get_vad_model

        self._session = get_vad_model().session
        self.reset()

    def reset(self) -> None:
        self._h = np.zeros((1, 1, 128), dtype=np.float32)
        self._c = np.zeros((1, 1, 128), dtype=np.float32)
        self._context = np.zeros(CONTEXT, dtype=np.float32)

    def __call__(self, chunk: np.ndarray) -> float:
        x = np.concatenate([self._context, chunk])[None, :]
        prob, self._h, self._c = self._session.run(None, {"input": x, "h": self._h, "c": self._c})
        self._context = chunk[-CONTEXT:]
        return float(prob[0])


class Listener:
    """Hands each finished utterance (16 kHz float32) to on_utterance. Audio is dropped while paused()."""

    def __init__(self, cfg: dict, on_utterance: Callable[[np.ndarray], None], paused: Callable[[], bool]):
        self.on_utterance = on_utterance
        self.paused = paused
        self.threshold = cfg["threshold"]
        self.silence_chunks = int(cfg["end_silence_ms"] / 32)
        self.max_chunks = int(cfg["max_utterance_s"] * 1000 / 32)
        self.vad = VAD()
        self._raw: queue.Queue = queue.Queue()

    def start(self) -> None:
        threading.Thread(target=self._run, daemon=True).start()

    def _callback(self, indata, frames, time_info, status) -> None:
        self._raw.put(indata[:, 0].copy())

    def _run(self) -> None:
        # A device reset (driver reload, another app reconfiguring the mic) can leave the stream
        # open but silent forever, so reopen it whenever audio stops arriving.
        while True:
            try:
                self._listen()
            except Exception as e:
                log.warning("hands-free mic failed (%s); retrying", e)
                time.sleep(2)

    def _listen(self) -> None:
        rate = int(sd.query_devices(sd.default.device[0], "input")["default_samplerate"])
        pre_roll = collections.deque(maxlen=10)  # ~320 ms before speech starts
        speech: list[np.ndarray] = []
        silent = 0
        pending = np.zeros(0, dtype=np.float32)
        with sd.InputStream(samplerate=rate, channels=1, dtype="float32", callback=self._callback):
            while True:
                try:
                    block = self._raw.get(timeout=2)
                except queue.Empty:
                    log.warning("hands-free mic stopped delivering audio; reopening")
                    return
                if self.paused():
                    pending, speech, silent = np.zeros(0, dtype=np.float32), [], 0
                    pre_roll.clear()
                    self.vad.reset()
                    continue
                pending = np.concatenate([pending, audio.resample(block, rate, audio.SAMPLE_RATE)])
                while pending.size >= CHUNK:
                    chunk, pending = pending[:CHUNK], pending[CHUNK:]
                    voiced = self.vad(chunk) >= self.threshold
                    if not speech:
                        pre_roll.append(chunk)
                        if voiced:
                            speech, silent = list(pre_roll), 0
                        continue
                    speech.append(chunk)
                    silent = 0 if voiced else silent + 1
                    if silent >= self.silence_chunks or len(speech) >= self.max_chunks:
                        self.on_utterance(np.concatenate(speech))
                        speech = []
                        pre_roll.clear()


_WORD = re.compile(r"[a-z']+")


def strip_wake(text: str, phrases: list[str], min_score: float = 80) -> str | None:
    """If text starts with a wake phrase (fuzzy, so "hey cramer" counts), return the rest; else None."""
    words = [(m.group(), m.end()) for m in _WORD.finditer(text.lower())]
    for phrase in sorted(phrases, key=len, reverse=True):
        n = len(phrase.split())
        if len(words) < n:
            continue
        heard = " ".join(w for w, _ in words[:n])
        if fuzz.ratio(heard, phrase.lower()) >= min_score:
            return text[words[n - 1][1]:].lstrip(" ,.!?;:-")
    # Whisper often mangles or drops the "hey" in a short clip ("A Kramer.", "Kramer."). Accept the
    # bare name only when it's nearly all that was said: a song lyric with the name in it shouldn't.
    names = {phrase.split()[-1].lower() for phrase in phrases}
    if len(words) <= 2 and any(fuzz.ratio(words[-1][0], name) >= min_score for name in names):
        return ""
    return None


def is_only_wake(text: str, phrases: list[str], min_score: float = 80) -> bool:
    """"Kramer, Kramer, Kramer" (say, from a song) has nothing left to send once the names are gone."""
    names = {w.lower() for phrase in phrases for w in phrase.split()}
    return all(any(fuzz.ratio(w, n) >= min_score for n in names) for w in _WORD.findall(text.lower()))
