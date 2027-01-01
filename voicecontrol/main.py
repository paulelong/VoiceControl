"""Push-to-talk voice bridge for Claude Code agents running in herdr."""

import logging
import queue
import sys
import threading
import time
import warnings
from dataclasses import dataclass
from pathlib import Path

from pynput import keyboard

from . import audio, commands, config, herdr, transcript, voices, wake
from .speakable import Speakable, strip_markdown
from .stt import Transcriber
from .tts import Speaker

log = logging.getLogger("voicecontrol")


def parse_key(name: str):
    return getattr(keyboard.Key, name, None) or keyboard.KeyCode.from_char(name)


def session_path(agent: dict) -> Path | None:
    """A new Claude session has no id (or transcript) until its first prompt."""
    session_id = (agent.get("agent_session") or {}).get("value")
    return transcript.find(session_id) if session_id else None


@dataclass
class PendingDialog:
    agent: dict
    options: dict[int, str]
    path: Path | None
    offset: int


class App:
    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.turn_timeout_ms = cfg["agent"]["turn_timeout_ms"]
        audio.configure(cfg["audio"])
        log.info("Loading speech models...")
        self.stt = Transcriber(cfg["stt"])
        self.player = audio.Player()
        self.speaker = Speaker(cfg["tts"], self.player)
        self.speakable = Speakable(cfg["speech"])
        self.recorder = audio.Recorder()
        names = cfg["hotkey"]["push_to_talk"]
        self.ptt_keys = {parse_key(n) for n in ([names] if isinstance(names, str) else names)}

        # (samples, hands_free) from push-to-talk or the wake-word listener.
        self.utterances: queue.Queue = queue.Queue()
        self.recording = False
        self.speak_lock = threading.Lock()
        self.wake_cfg = cfg["wake"]
        self.speaking = False
        self.echo_until = 0.0  # keep the hands-free mic shut briefly after speech ends
        self.armed_until = 0.0  # after a bare "Hey Kramer", the next utterance is the request
        self.listener = None
        if self.wake_cfg["enabled"]:
            self.listener = wake.Listener(self.wake_cfg, lambda s: self.utterances.put((s, True)), self.mic_paused)
        # Turns run per agent, so a long task in one pane doesn't block talking to another.
        self.active: set[str] = set()
        self.pending: dict[str, PendingDialog] = {}
        self.pinned: str | None = None
        self.last_target: dict | None = None
        self.voices = voices.VoiceBook(cfg["tts"]["voice"], cfg["voices"]) if cfg["tts"]["per_agent"] else None
        self.last_reply = ""
        self.last_reply_voice: str | None = None
        self.last_spoken = ""
        self.last_voice: str | None = None

    # --- hotkey -----------------------------------------------------------------------

    def on_press(self, key) -> None:
        if key not in self.ptt_keys or self.recording:
            return
        self.recording = True
        self.player.stop()  # barge-in
        self.player.earcon(audio.EARCON_START)
        self.recorder.start()

    def on_release(self, key) -> None:
        if key not in self.ptt_keys or not self.recording:
            return
        self.recording = False
        self.utterances.put((self.recorder.stop(), False))
        self.player.earcon(audio.EARCON_STOP)

    def mic_paused(self) -> bool:
        """Hands-free listening ignores push-to-talk and the bridge's own speech and beeps."""
        return self.recording or self.speaking or self.player.busy or time.monotonic() < self.echo_until

    # --- speech -----------------------------------------------------------------------

    def say(self, text: str, voice: str | None = None) -> None:
        if not text:
            return
        with self.speak_lock:
            # A background agent may finish while you're talking; don't speak over the mic.
            while self.recording:
                time.sleep(0.1)
            log.info("🔊 %s%s", f"[{voice}] " if voice else "", text)
            self.last_spoken, self.last_voice = text, voice
            self.speaking = True
            try:
                self.speaker.say(text, voice)
            finally:
                self.speaking = False
                self.echo_until = time.monotonic() + 0.6

    def voice_of(self, agent: dict) -> str | None:
        return self.voices.voice_for(agent, herdr.claude_agents()) if self.voices else None

    def label(self, agent: dict) -> str:
        """Name the agent when it isn't the one you're currently talking to."""
        focused = herdr.focused_claude()
        current = self.pinned or (focused or self.last_target or {}).get("pane_id")
        return "" if agent["pane_id"] == current else f"From {commands.describe(agent)}: "

    # --- targeting ----------------------------------------------------------------------

    def target(self) -> dict | None:
        if self.pinned:
            try:
                self.last_target = herdr.get(self.pinned)
                return self.last_target
            except herdr.HerdrError:
                self.say("The pinned agent is gone. Following focus again.")
                self.pinned = None
        agent = herdr.focused_claude()
        if agent:
            self.last_target = agent
            return agent
        # The voice pane itself may be focused; keep talking to whoever we spoke to last.
        if self.last_target:
            try:
                return herdr.get(self.last_target["pane_id"])
            except herdr.HerdrError:
                self.last_target = None
        return None

    # --- utterance handling -------------------------------------------------------------

    def handle(self, samples, hands_free: bool) -> None:
        text = self.stt.transcribe(samples)
        if not text:
            return
        if hands_free:
            text = self.accept_hands_free(text)
        elif self.listener:
            # Saying the wake phrase out of habit while holding the key shouldn't reach Claude.
            rest = wake.strip_wake(text, self.wake_cfg["phrases"])
            text = text if rest is None else rest
        if not text:
            return
        log.info("🎤 %s", text)

        agent = self.target()
        pane = agent["pane_id"] if agent else None
        if pane in self.pending and (keys := commands.answer_keys(text, self.pending[pane].options)):
            self.answer_dialog(pane, keys)
            return
        if cmd := commands.parse(text):
            self.run_command(cmd, agent)
            return
        if not agent:
            self.player.earcon(audio.EARCON_ERROR)
            self.say("No Claude agent is focused in herdr.")
            return
        if pane in self.pending:
            self.say("It's waiting for an answer. Say yes, always, no, or an option number.")
            return
        if pane in self.active:
            self.say("That agent is still working. Say stop to interrupt, or switch to another one.")
            return
        self.active.add(pane)
        threading.Thread(target=self.run_turn, args=(agent, text), daemon=True).start()

    def accept_hands_free(self, text: str) -> str | None:
        """Return the request if this utterance was meant for us, else None (room speech is dropped)."""
        if time.monotonic() < self.armed_until:
            self.armed_until = 0.0
        else:
            rest = wake.strip_wake(text, self.wake_cfg["phrases"])
            if rest and wake.is_only_wake(rest, self.wake_cfg["phrases"]):
                log.info("· ignored a repeated wake phrase (music?): %s", text)
                return None
            if rest is None:
                # Show short utterances: they're usually a misheard wake phrase worth seeing.
                shown = f": {text}" if len(text.split()) <= 4 else ""
                log.info("· heard speech without the wake phrase%s", shown)
                return None
            if not rest:
                log.info("👂 listening")
                self.player.earcon(audio.EARCON_START)
                self.armed_until = time.monotonic() + self.wake_cfg["follow_up_s"]
                return None
            text = rest
        self.player.earcon(audio.EARCON_STOP)
        return text

    def run_command(self, cmd: commands.Command, agent: dict | None) -> None:
        log.info("⌘ %s %s", cmd.name, cmd.arg)
        if cmd.name == "switch":
            agent = commands.match_agent(cmd.arg, herdr.claude_agents())
            if not agent:
                self.say(f"I couldn't find an agent matching {cmd.arg}.")
                return
            self.pinned = agent["pane_id"]
            self.last_target = agent
            self.say(f"Now talking to {commands.describe(agent)}.", self.voice_of(agent))
        elif cmd.name == "voice":
            if not self.voices:
                self.say("Per-agent voices are turned off in the config.")
            elif not agent:
                self.say("No agent selected.")
            elif voice := self.voices.change(agent, herdr.claude_agents(), cmd.arg):
                self.say(f"I'm {voices.display_name(voice)}. How's this?", voice)
            else:
                self.say(f"I don't have a voice called {cmd.arg}.")
        elif cmd.name == "follow":
            self.pinned = None
            self.say("Following the focused agent.")
        elif cmd.name == "interrupt":
            if agent:
                self.pending.pop(agent["pane_id"], None)
                herdr.send_keys(agent["pane_id"], "esc")
                self.say("Stopped.")
        elif cmd.name == "quiet":
            self.player.stop()
        elif cmd.name == "repeat":
            self.say(self.last_spoken or "There's nothing to repeat yet.", self.last_voice)
        elif cmd.name == "read_all":
            if self.last_reply:
                self.say(strip_markdown(self.last_reply), self.last_reply_voice)
            else:
                self.say("There's no reply yet.")
        elif cmd.name == "status":
            if agent:
                pin = "pinned" if self.pinned else "following focus"
                status = f"{commands.describe(agent)}, {agent['agent_status']}, {pin}."
            else:
                status = "No agent selected."
            others = [commands.describe(herdr.get(p)) for p in self.active | set(self.pending) if p != (agent or {}).get("pane_id")]
            if others:
                status += " Also waiting on: " + ". ".join(others) + "."
            self.say(status)
        elif cmd.name == "list":
            names = [commands.describe(a) for a in herdr.claude_agents()]
            self.say(f"{len(names)} agents. " + ". ".join(names))

    # --- agent turns --------------------------------------------------------------------

    def run_turn(self, agent: dict, text: str) -> None:
        path = session_path(agent)
        offset = transcript.size(path)
        try:
            log.info("→ %s", commands.describe(agent))
            herdr.prompt(agent["pane_id"], text, self.turn_timeout_ms)
        except herdr.HerdrError as e:
            if e.code != "agent_blocked":
                self.active.discard(agent["pane_id"])
                log.error("prompt failed: %s", e)
                self.say(f"Sending to Claude failed: {e.code.replace('_', ' ')}.")
                return
        self.after_settle(agent, path, offset)

    def after_settle(self, agent: dict, path: Path | None, offset: int) -> None:
        try:
            status = herdr.get(agent["pane_id"])["agent_status"]
            if status == "blocked":
                self.announce_dialog(agent, path, offset)
                return
            self.speak_reply(agent, path, offset)
        except Exception as e:
            log.exception("turn failed")
            self.say(f"Something went wrong: {e}")
        self.active.discard(agent["pane_id"])

    def speak_reply(self, agent: dict, path: Path | None, offset: int) -> None:
        if path is None:
            # Session file didn't exist before this turn; only trust the latest reply.
            path = session_path(herdr.get(agent["pane_id"]))
            texts = transcript.wait_for_reply(path, 0)[-1:] if path else []
        else:
            texts = transcript.wait_for_reply(path, offset)
        voice = self.voice_of(agent)
        if not texts:
            self.say(f"{self.label(agent)}Claude finished, but I couldn't find a reply.", voice)
            return
        self.last_reply, self.last_reply_voice = "\n\n".join(texts), voice
        spoken = self.label(agent) + self.speakable.reply(self.last_reply)
        # Free the agent before speaking so you can follow up while the reply is still playing.
        self.active.discard(agent["pane_id"])
        self.say(spoken, voice)

    def announce_dialog(self, agent: dict, path: Path | None, offset: int) -> None:
        screen = herdr.read(agent["pane_id"], "visible")
        self.pending[agent["pane_id"]] = PendingDialog(agent, commands.dialog_options(screen), path, offset)
        self.say(self.label(agent) + self.speakable.dialog(screen), self.voice_of(agent))

    def answer_dialog(self, pane: str, keys: list[str]) -> None:
        pending = self.pending.pop(pane)
        log.info("⌨ %s", " ".join(keys))
        herdr.send_keys(pending.agent["pane_id"], *keys)

        def resume():
            pane = pending.agent["pane_id"]
            # The agent reads as blocked for a moment after the keypress; a plain wait would
            # match that stale state immediately.
            deadline = time.monotonic() + 5
            while herdr.get(pane)["agent_status"] == "blocked" and time.monotonic() < deadline:
                time.sleep(0.25)
            try:
                herdr.wait(pane, self.turn_timeout_ms)
            except herdr.HerdrError as e:
                log.warning("wait failed: %s", e)
            self.after_settle(pending.agent, pending.path, pending.offset)

        threading.Thread(target=resume, daemon=True).start()

    # --- main loop ----------------------------------------------------------------------

    def run(self) -> None:
        listener = keyboard.Listener(on_press=self.on_press, on_release=self.on_release, daemon=True)
        listener.start()
        if self.listener:
            self.listener.start()
            log.info("Listening for %s.", " or ".join(f'"{p}"' for p in self.wake_cfg["phrases"]))
        log.info("Ready. Hold %s to talk.", " or ".join(map(str, self.ptt_keys)))
        self.say("Voice control ready.")
        while True:
            try:
                samples, hands_free = self.utterances.get(timeout=0.5)
            except queue.Empty:
                continue
            try:
                self.handle(samples, hands_free)
            except Exception as e:
                log.exception("handling failed")
                self.say(f"Error: {e}")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S")
    noisy = ("httpx", "httpcore", "huggingface_hub", "faster_whisper", "phonemizer", "kokoro_onnx")
    for handler in logging.getLogger().handlers:
        handler.addFilter(lambda record: record.levelno >= logging.ERROR or not record.name.startswith(noisy))
    warnings.filterwarnings("ignore", message=".*symlinks.*")
    if "--list-devices" in sys.argv:
        audio.list_devices()
        return
    try:
        App(config.load()).run()
    except KeyboardInterrupt:
        pass
    except RuntimeError as e:
        log.error("%s", e)
        sys.exit(1)


if __name__ == "__main__":
    main()
