"""Speech-to-text with faster-whisper, kept warm on the GPU."""

import logging
import os
import sys
from pathlib import Path

import numpy as np

log = logging.getLogger(__name__)


def _add_cuda_dll_dirs() -> None:
    """The nvidia-* wheels ship cuBLAS/cuDNN DLLs that ctranslate2 needs on Windows."""
    if sys.platform != "win32":
        return
    try:
        import nvidia
    except ImportError:
        return
    for base in nvidia.__path__:
        for bin_dir in Path(base).glob("*/bin"):
            os.add_dll_directory(str(bin_dir))
            os.environ["PATH"] = f"{bin_dir}{os.pathsep}{os.environ['PATH']}"


class Transcriber:
    def __init__(self, cfg: dict):
        _add_cuda_dll_dirs()
        from faster_whisper import WhisperModel

        self.language = cfg["language"]
        self.vocabulary = cfg.get("vocabulary", "")
        try:
            self.model = WhisperModel(cfg["model"], device=cfg["device"], compute_type=cfg["compute_type"])
            self._warm_up()
        except Exception as e:
            if cfg["device"] == "cpu":
                raise
            log.warning("CUDA Whisper failed (%s); falling back to CPU int8", e)
            self.model = WhisperModel(cfg["model"], device="cpu", compute_type="int8")

    def _warm_up(self) -> None:
        list(self.model.transcribe(np.zeros(16_000, dtype=np.float32), language=self.language)[0])

    def transcribe(self, audio: np.ndarray) -> str:
        if audio.size < 16_000 * 0.3 or float(np.abs(audio).max()) < 0.01:
            return ""
        segments, _ = self.model.transcribe(
            audio,
            language=self.language,
            initial_prompt=self.vocabulary or None,
            vad_filter=True,
            beam_size=5,
        )
        return " ".join(s.text.strip() for s in segments).strip()


if __name__ == "__main__":
    import wave

    from . import config

    logging.basicConfig(level=logging.INFO)
    with wave.open(sys.argv[1], "rb") as w:
        pcm = np.frombuffer(w.readframes(w.getnframes()), dtype=np.int16).astype(np.float32) / 32768
    print(Transcriber(config.load()["stt"]).transcribe(pcm))
