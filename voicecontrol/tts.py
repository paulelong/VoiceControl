"""Text-to-speech with Kokoro (ONNX). Synthesizes sentence by sentence so speech starts quickly."""

import logging
import queue
import re
import sys
import threading
import urllib.request

from .audio import Player
from .config import MODELS_DIR

log = logging.getLogger(__name__)

MODEL_URL = "https://github.com/thewh1teagle/kokoro-onnx/releases/download/model-files-v1.0/"
MODEL_FILES = ["kokoro-v1.0.onnx", "voices-v1.0.bin"]


def _ensure_models() -> None:
    MODELS_DIR.mkdir(exist_ok=True)
    for name in MODEL_FILES:
        target = MODELS_DIR / name
        if not target.exists():
            log.info("Downloading %s ...", name)
            tmp = target.with_suffix(".part")
            urllib.request.urlretrieve(MODEL_URL + name, tmp)
            tmp.rename(target)


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+|\n+", text)
    return [p.strip() for p in parts if p.strip()]


class Speaker:
    def __init__(self, cfg: dict, player: Player):
        _ensure_models()
        from kokoro_onnx import Kokoro

        self.kokoro = Kokoro(str(MODELS_DIR / MODEL_FILES[0]), str(MODELS_DIR / MODEL_FILES[1]))
        self.voice = cfg["voice"]
        self.speed = cfg["speed"]
        self.player = player

    def say(self, text: str, voice: str | None = None) -> bool:
        """Speak text, blocking until finished. Returns False if interrupted."""
        voice = voice or self.voice
        lang = "en-gb" if voice.startswith("b") else "en-us"
        self.player.reset()
        clips: queue.Queue = queue.Queue(maxsize=2)

        def synthesize():
            for sentence in split_sentences(text):
                if self.player._stopped.is_set():
                    break
                samples, rate = self.kokoro.create(sentence, voice=voice, speed=self.speed, lang=lang)
                clips.put((samples, rate))
            clips.put(None)

        threading.Thread(target=synthesize, daemon=True).start()
        while (clip := clips.get()) is not None:
            if not self.player.play(*clip):
                # Drain so the synth thread can exit.
                while clips.get() is not None:
                    pass
                return False
        return True


if __name__ == "__main__":
    from . import config

    logging.basicConfig(level=logging.INFO)
    Speaker(config.load()["tts"], Player()).say(" ".join(sys.argv[1:]) or "Hello from voice control.")
