"""Turn Claude's markdown replies into something worth listening to."""

import logging
import os
import re
import subprocess

log = logging.getLogger(__name__)

SUMMARY_PROMPT = (
    "You convert a coding assistant's reply into speech for a user who is listening, not reading. "
    "Rewrite it as at most {n} short conversational sentences in plain spoken English. "
    "Keep the key outcome, any question the assistant asked, and anything the user must decide or do. "
    "Skip caveats, and don't mention things that didn't happen or need no action. "
    "Never read code, file paths, URLs, commands or tables aloud; describe them briefly instead. "
    "No markdown, no lists, no preamble. Output only the sentences to speak."
)

DIALOG_PROMPT = (
    "Below is a terminal screen showing a coding assistant waiting for the user's approval or answer. "
    "In one or two short spoken sentences starting with 'Claude wants to' or 'Claude asks', "
    "say what it wants and list the choices by number. "
    "Never read long commands verbatim; describe them. No markdown. Output only the sentences to speak."
)


def strip_markdown(text: str) -> str:
    text = re.sub(r"```.*?```", " (code block omitted) ", text, flags=re.S)
    text = re.sub(r"^\s*\|.*\|\s*$", "", text, flags=re.M)  # table rows
    text = re.sub(r"`([^`]{0,40})`", r"\1", text)  # short inline code: keep words
    text = re.sub(r"`[^`]*`", "", text)
    text = re.sub(r"\[([^\]]+)\]\([^)]+\)", r"\1", text)  # links -> label
    text = re.sub(r"https?://\S+", "a link", text)
    text = re.sub(r"(?:[A-Za-z]:)?[\\/][\w.\-\\/]+", "", text)  # paths
    text = re.sub(r"^\s*#+\s*", "", text, flags=re.M)
    text = re.sub(r"^\s*[-*+]\s+", "", text, flags=re.M)
    text = re.sub(r"[*_~>#]", "", text)
    return re.sub(r"\s+", " ", text).strip()


def _claude(system: str, text: str, model: str, timeout: float) -> str:
    # Drop herdr's pane context so the helper isn't reported as an agent in our pane.
    env = {k: v for k, v in os.environ.items() if not k.startswith("HERDR_")}
    proc = subprocess.run(
        [
            "claude", "-p",
            "--model", model,
            "--system-prompt", system,
            "--tools", "",
            "--no-session-persistence",
            "--setting-sources", "",
        ],
        input=text,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
        env=env,
    )
    if proc.returncode != 0 or not proc.stdout.strip():
        raise RuntimeError(proc.stderr.strip() or "empty response")
    return proc.stdout.strip()


class Speakable:
    def __init__(self, cfg: dict):
        self.summarize = cfg["summarize"]
        self.model = cfg["summary_model"]
        self.max_sentences = cfg["max_sentences"]
        self.timeout = cfg["summary_timeout_s"]

    def reply(self, text: str) -> str:
        plain = strip_markdown(text)
        # Short plain replies don't need a summary round-trip.
        if not self.summarize or (len(plain) < 200 and "```" not in text):
            return plain
        try:
            return _claude(SUMMARY_PROMPT.format(n=self.max_sentences), text, self.model, self.timeout)
        except Exception as e:
            log.warning("Summary failed (%s); reading stripped text", e)
            return plain

    def dialog(self, screen: str) -> str:
        try:
            return _claude(DIALOG_PROMPT, screen, self.model, self.timeout)
        except Exception as e:
            log.warning("Dialog summary failed (%s)", e)
            return "Claude is waiting for your approval. Say yes, always, or no."
