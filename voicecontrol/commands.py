"""Voice commands handled by the bridge itself, never sent to Claude."""

import re
from dataclasses import dataclass
from pathlib import PureWindowsPath

from rapidfuzz import fuzz, process

NUMBER_WORDS = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "first": 1, "second": 2, "third": 3}


@dataclass
class Command:
    name: str
    arg: str = ""


PATTERNS = [
    (r"(?:use|try) (?:the )?([\w-]+) voice", "voice"),
    (r"(?:change|switch|new|different|another|next) (?:the |your |a )?voice", "voice"),
    (r"(?:switch|talk|go|change) to (?:the )?(.+?)(?: agent)?", "switch"),
    (r"follow (?:the )?focus", "follow"),
    (r"(?:stop|cancel|interrupt)(?: claude| that| it)?", "interrupt"),
    (r"(?:quiet|be quiet|shut up|silence|hush)", "quiet"),
    (r"(?:repeat|repeat that|say that again|what did (?:you|it|claude) say)", "repeat"),
    (r"(?:read (?:it|that) all|read (?:the )?whole (?:thing|reply)|read everything|read (?:the )?full (?:reply|response))", "read_all"),
    (r"(?:which agent|what agent|status|who am i talking to)", "status"),
    (r"(?:list|what are the) agents", "list"),
]


def normalize(text: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s'-]", " ", text.lower())).strip()


def parse(text: str) -> Command | None:
    norm = re.sub(r"\b(?:please|thanks|thank you|okay|ok|hey claude)\b", " ", normalize(text))
    norm = re.sub(r"\s+", " ", norm).strip()
    for pattern, name in PATTERNS:
        if m := re.fullmatch(pattern, norm):
            return Command(name, m.group(1) if m.groups() else "")
    return None


def _split_camel(name: str) -> str:
    return re.sub(r"(?<=[a-z])(?=[A-Z])", " ", name)


def describe(agent: dict) -> str:
    folder = _split_camel(PureWindowsPath(agent.get("cwd", "")).name)
    title = agent.get("terminal_title_stripped") or ""
    return f"{folder}: {title}" if title and title != "Claude Code" else folder


def _agent_score(query: str, choice: str, **_) -> float:
    # WRatio copes with run-together names ("studiostreamer"); token_set_ratio separates
    # several agents that share a folder by their tab titles.
    return fuzz.WRatio(query, choice) + fuzz.token_set_ratio(query, choice)


def match_agent(query: str, agents: list[dict], threshold: int = 110) -> dict | None:
    if not agents:
        return None
    choices = {
        i: " ".join(filter(None, [agent.get("name"), describe(agent)])).lower() for i, agent in enumerate(agents)
    }
    best = process.extractOne(query.lower(), choices, scorer=_agent_score)
    return agents[best[2]] if best and best[1] >= threshold else None


# --- approval / question dialogs ---------------------------------------------------------

OPTION_RE = re.compile(r"^[\s│|]*(?:❯|>)?\s*(\d+)\.\s+(.+?)[\s│|]*$")


def dialog_options(screen: str) -> dict[int, str]:
    options = {}
    for line in screen.splitlines():
        if m := OPTION_RE.match(line):
            options[int(m.group(1))] = m.group(2).strip()
    return options


def answer_keys(text: str, options: dict[int, str]) -> list[str] | None:
    """Map a spoken answer to the keys that select it. None if the answer is unclear."""
    norm = normalize(text)
    words = set(norm.split())

    if m := re.search(r"\b(\d)\b", norm):
        return [m.group(1)]
    for word, n in NUMBER_WORDS.items():
        if re.search(rf"\b(?:option |number )?{word}\b", norm) and n in options:
            return [str(n)]
    if words & {"always", "remember"} or "don't ask" in norm:
        for n, label in options.items():
            if re.search(r"don't ask again|always|allow all", label, re.I):
                return [str(n)]
    if words & {"no", "nope", "deny", "reject", "don't", "cancel"}:
        return ["esc"]
    if words & {"yes", "yeah", "yep", "sure", "approve", "allow", "ok", "okay", "go", "proceed"}:
        for n, label in sorted(options.items()):
            if label.lower().startswith("yes"):
                return [str(n)]
        return ["1"] if options else ["enter"]
    if options:
        best = process.extractOne(norm, options, scorer=fuzz.WRatio)
        if best and best[1] >= 75:
            return [str(best[2])]
    return None
