"""Read Claude Code session transcripts (~/.claude/projects/*/<session_id>.jsonl)."""

import json
import time
from pathlib import Path

PROJECTS = Path.home() / ".claude" / "projects"


def find(session_id: str) -> Path | None:
    return next(PROJECTS.glob(f"*/{session_id}.jsonl"), None)


def size(path: Path | None) -> int:
    return path.stat().st_size if path and path.exists() else 0


def assistant_texts_since(path: Path, offset: int) -> list[str]:
    """Text blocks from main-thread assistant messages appended after `offset`."""
    with open(path, "rb") as f:
        f.seek(offset)
        raw = f.read()
    texts = []
    for line in raw.decode("utf-8", errors="replace").splitlines():
        try:
            entry = json.loads(line)
        except json.JSONDecodeError:
            continue
        if entry.get("type") != "assistant" or entry.get("isSidechain"):
            continue
        for block in entry.get("message", {}).get("content", []):
            if isinstance(block, dict) and block.get("type") == "text" and block.get("text", "").strip():
                texts.append(block["text"].strip())
    return texts


def wait_for_reply(path: Path, offset: int, settle_s: float = 0.6, max_wait_s: float = 5.0) -> list[str]:
    """The agent may report idle a moment before the transcript is flushed; wait until the file stops growing."""
    deadline = time.monotonic() + max_wait_s
    last = -1
    while time.monotonic() < deadline:
        current = size(path)
        if current == last and current > offset:
            break
        last = current
        time.sleep(settle_s)
    return assistant_texts_since(path, offset)
