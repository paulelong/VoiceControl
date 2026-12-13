"""Give each Claude conversation its own Kokoro voice, remembered across restarts."""

import json
import logging
import threading
from pathlib import Path

from rapidfuzz import fuzz, process

from .config import ROOT

log = logging.getLogger(__name__)

STORE = ROOT / "voices.json"

# English voices, roughly best-sounding first. a = American, b = British; f/m = female/male.
POOL = [
    "af_bella", "am_michael", "bf_emma", "am_fenrir", "af_nicole", "bm_george", "af_aoede", "am_puck",
    "bf_isabella", "bm_fable", "af_kore", "am_echo", "af_sarah", "bm_lewis", "af_sky", "am_eric",
    "af_nova", "am_liam", "bf_alice", "bm_daniel", "af_alloy", "am_onyx", "af_jessica", "af_river",
    "bf_lily", "am_adam", "af_heart",
]


def lang(voice: str) -> str:
    return "en-gb" if voice.startswith("b") else "en-us"


def display_name(voice: str) -> str:
    return voice.split("_", 1)[1].capitalize()


def conversation_key(agent: dict) -> str:
    return (agent.get("agent_session") or {}).get("value") or agent["pane_id"]


class VoiceBook:
    def __init__(self, system_voice: str, overrides: dict[str, str]):
        self.system_voice = system_voice
        self.overrides = {k.lower(): v for k, v in overrides.items()}
        self.pool = [v for v in POOL if v != system_voice]
        self.lock = threading.Lock()
        try:
            self.assigned: dict[str, str] = json.loads(STORE.read_text())
        except (OSError, ValueError):
            self.assigned = {}

    def _save(self) -> None:
        try:
            STORE.write_text(json.dumps(self.assigned, indent=1))
        except OSError as e:
            log.warning("Couldn't save voices: %s", e)

    def _override(self, agent: dict) -> str | None:
        haystack = f"{agent.get('cwd', '')} {agent.get('terminal_title_stripped', '')} {agent.get('name', '')}".lower()
        return next((v for k, v in self.overrides.items() if k in haystack), None)

    def _next_free(self, live: list[dict], skip: str | None = None) -> str:
        in_use = {self.assigned.get(conversation_key(a)) for a in live} | {skip}
        free = [v for v in self.pool if v not in in_use]
        return free[0] if free else self.pool[len(self.assigned) % len(self.pool)]

    def voice_for(self, agent: dict, live: list[dict]) -> str:
        if voice := self._override(agent):
            return voice
        key = conversation_key(agent)
        with self.lock:
            if key not in self.assigned:
                self.assigned[key] = self._next_free(live)
                self._save()
            return self.assigned[key]

    def change(self, agent: dict, live: list[dict], wanted: str = "") -> str | None:
        """Assign the named voice, or the next free one. None if the name matches nothing."""
        key = conversation_key(agent)
        with self.lock:
            if wanted:
                names = {v: display_name(v).lower() for v in POOL}
                best = process.extractOne(wanted.lower(), names, scorer=fuzz.WRatio)
                if not best or best[1] < 70:
                    return None
                voice = best[2]
            else:
                voice = self._next_free(live, skip=self.assigned.get(key))
            self.assigned[key] = voice
            self._save()
            return voice
