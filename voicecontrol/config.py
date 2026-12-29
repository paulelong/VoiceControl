import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = ROOT / "models"

DEFAULTS = {
    "hotkey": {"push_to_talk": ["alt_r", "alt_gr"]},
    "audio": {"input_device": "", "output_device": ""},
    "stt": {
        "model": "large-v3-turbo",
        "device": "cuda",
        "compute_type": "float16",
        "language": "en",
        "vocabulary": "Claude, herdr",
    },
    "tts": {"voice": "af_heart", "speed": 1.1, "per_agent": True},
    "voices": {},
    "speech": {"summarize": True, "summary_model": "haiku", "max_sentences": 3, "summary_timeout_s": 30},
    "agent": {"turn_timeout_ms": 1_800_000},
    "wake": {
        "enabled": True,
        "phrases": ["hey kramer"],
        "follow_up_s": 8,
        "threshold": 0.5,
        "end_silence_ms": 800,
        "max_utterance_s": 30,
    },
}


def load(path: Path | None = None) -> dict:
    path = path or ROOT / "config.toml"
    cfg = {section: dict(values) for section, values in DEFAULTS.items()}
    if path.exists():
        with open(path, "rb") as f:
            for section, values in tomllib.load(f).items():
                cfg.setdefault(section, {}).update(values)
    return cfg
