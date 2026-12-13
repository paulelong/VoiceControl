"""Thin wrappers over the herdr CLI. Every call returns parsed JSON."""

import json
import subprocess


class HerdrError(RuntimeError):
    def __init__(self, code: str, message: str):
        super().__init__(f"{code}: {message}")
        self.code = code


def _run(*args: str, timeout: float | None = 30) -> dict:
    proc = subprocess.run(
        ["herdr", *args],
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        timeout=timeout,
    )
    out = proc.stdout.strip() or proc.stderr.strip()
    try:
        data = json.loads(out)
    except json.JSONDecodeError:
        if proc.returncode != 0:
            raise HerdrError("cli_error", out)
        return {"text": out}
    if "error" in data:
        err = data["error"]
        raise HerdrError(err.get("code", "error"), err.get("message", str(err)))
    return data.get("result", data)


def list_agents() -> list[dict]:
    return _run("agent", "list")["agents"]


def claude_agents() -> list[dict]:
    return [a for a in list_agents() if a.get("agent") == "claude"]


def focused_claude() -> dict | None:
    return next((a for a in claude_agents() if a.get("focused")), None)


def get(pane: str) -> dict:
    return _run("agent", "get", pane)["agent"]


def prompt(pane: str, text: str, timeout_ms: int) -> dict:
    """Submit a prompt and block until the agent settles (idle, done or blocked)."""
    return _run("agent", "prompt", pane, text, "--wait", "--timeout", str(timeout_ms), timeout=timeout_ms / 1000 + 30)


def wait(pane: str, timeout_ms: int) -> dict:
    return _run("agent", "wait", pane, "--timeout", str(timeout_ms), timeout=timeout_ms / 1000 + 30)


def read(pane: str, source: str = "visible", lines: int | None = None) -> str:
    args = ["agent", "read", pane, "--source", source]
    if lines:
        args += ["--lines", str(lines)]
    result = _run(*args)
    return result.get("text") or result.get("output") or result.get("content") or json.dumps(result)


def send_keys(pane: str, *keys: str) -> dict:
    return _run("agent", "send-keys", pane, *keys)


def notify(message: str) -> None:
    try:
        _run("notification", "show", message, timeout=5)
    except Exception:
        pass
