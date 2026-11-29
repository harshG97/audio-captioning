"""Turn the rows of demo.caption.describe into what the page shows."""
from __future__ import annotations

from typing import Iterable, Optional, Sequence

SILENT = "(near silence)"
HEADERS = ("Time",)


def clock(seconds: float) -> str:
    """12.0 -> '0:12'; whole seconds, rounded down."""
    whole = int(seconds)
    return f"{whole // 60}:{whole % 60:02d}"


def time_range(start: float, end: float) -> str:
    return f"{clock(start)} to {clock(end)}"


def merge_repeats(captions: Iterable[Optional[str]]) -> list[str]:
    """Captions in order, without empty ones, without a final full stop, and
    without a caption that only repeats the one before it."""
    kept: list[str] = []
    for caption in captions:
        caption = (caption or "").strip().rstrip(".").strip()
        if caption and (not kept or kept[-1] != caption):
            kept.append(caption)
    return kept


def stitch(captions: Iterable[Optional[str]]) -> str:
    """One line for a clip of several windows: 'a, followed by b, then c'.
    The windows are in time order, so the linking words only say what the
    order already says."""
    parts = merge_repeats(captions)
    if not parts:
        return ""
    line = parts[0]
    for i, part in enumerate(parts[1:]):
        line += (", followed by " if i == 0 else ", then ") + part
    return line


def labels_text(row: dict, models: Sequence[str]) -> str:
    """The sound labels the models were shown for a window, each once."""
    seen: list[str] = []
    for model in models:
        for name in row["details"].get(model, {}).get("labels_shown", []):
            if name not in seen:
                seen.append(name)
    return ", ".join(seen)


def table(rows: list[dict], models: Sequence[str]) -> list[list[str]]:
    """One line per window: time, then one caption per model."""
    out = []
    for row in rows:
        captions = [SILENT if row["near_silent"] else row["captions"].get(m, "") for m in models]
        out.append([time_range(row["start"], row["end"]), *captions])
    return out


def sounds(rows: list[dict], models: Sequence[str]) -> str:
    """The sound labels the models were given, as Markdown; '' when there are none."""
    heard = [(time_range(r["start"], r["end"]), labels_text(r, models)) for r in rows if not r["near_silent"]]
    heard = [(when, names) for when, names in heard if names]
    if not heard:
        return ""
    if len(rows) == 1:
        return f"Sounds detected: {cell(heard[0][1])}"
    return "Sounds detected\n\n" + "\n".join(f"* {when}: {cell(names)}" for when, names in heard)


def summaries(rows: list[dict], models: Sequence[str]) -> dict[str, str]:
    """A stitched line per model, only when more than one window was captioned."""
    captioned = [r for r in rows if not r["near_silent"]]
    if len(captioned) < 2:
        return {}
    return {m: stitch(r["captions"].get(m) for r in captioned) for m in models}


def notes(rows: list[dict], seconds: float, cut: bool, max_seconds: float) -> list[str]:
    """What the visitor should know about how the clip was handled.

    seconds is the length of what was read (at most max_seconds); cut says
    the file was longer than that.
    """
    out = []
    if cut:
        out.append(f"Only the first {max_seconds:g} seconds were used.")
    if rows and all(r["near_silent"] for r in rows):
        out.append("The clip is near silent, so there is nothing to caption. "
                   "If you recorded it, check that the microphone is on.")
        return out
    left_out = seconds - rows[-1]["end"] if rows else 0.0
    if left_out > 0.05:
        out.append(f"The last {left_out:.1f} seconds were too short to caption on their own and were left out.")
    looped = [r for r in rows if r["looped"] and not r["near_silent"]]
    if looped and len(rows) == 1:
        out.append("The clip is shorter than 10 seconds, so it was repeated to fill 10 seconds, "
                   "the length the models were trained on.")
    elif looped:
        out.append(f"The last part ({time_range(looped[-1]['start'], looped[-1]['end'])}) is shorter than "
                   "10 seconds and was repeated to fill them.")
    if any(r["near_silent"] for r in rows):
        out.append(f"Parts marked {SILENT} were not captioned.")
    return out


def cell(text: str) -> str:
    """Text safe inside a Markdown table cell."""
    return " ".join(str(text).split()).replace("\\", "\\\\").replace("|", "\\|").replace("<", "&lt;") or " "


def markdown_table(headers: Sequence[str], lines: Sequence[Sequence[str]]) -> str:
    out = ["| " + " | ".join(cell(h) for h in headers) + " |", "|" + " --- |" * len(headers)]
    out += ["| " + " | ".join(cell(c) for c in line) + " |" for line in lines]
    return "\n".join(out)


def result_markdown(rows: list[dict], models: Sequence[str], seconds: Optional[float] = None,
                    cut: bool = False, max_seconds: float = 30.0) -> str:
    """Everything shown for one clip: the table, the one-line summaries, the
    sounds detected, the notes. Without seconds (a stored example) no notes are made."""
    parts = [markdown_table([*HEADERS, *models], table(rows, models))]
    lines = summaries(rows, models)
    if lines:
        parts.append("**The whole clip in one line**\n\n" +
                     "\n".join(f"* {cell(m)}: {cell(line)}" for m, line in lines.items()))
    heard = sounds(rows, models)
    if heard:
        parts.append(heard)
    if seconds is not None:
        parts += notes(rows, seconds, cut, max_seconds)
    return "\n\n".join(parts)
