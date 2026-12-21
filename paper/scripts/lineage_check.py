"""Checks of paper/data/lineage.json, the ancestry of the final model.

    python paper/scripts/lineage_check.py

For every segment it checks that
  (a) the segment follows on from the one before it: from_update equals the previous
      to_update, or the segment states in gap_explained_by why it does not;
  (b) every file named in start_save and sources exists. A source written
      'path:N fragment' must also have the fragment on line N of that file.
It prints one line per segment and exits with 1 when anything fails.
"""
from __future__ import annotations

import json
import re
import sys
from pathlib import Path

PAPER = Path(__file__).resolve().parents[1]
REPO = PAPER.parent
DATA = PAPER / "data" / "lineage.json"

_lines: dict[Path, list[str]] = {}


def lines_of(path: Path) -> list[str]:
    if path not in _lines:
        _lines[path] = path.read_text(encoding="utf-8").split("\n")
    return _lines[path]


def check_source(source: str) -> str | None:
    """Return a problem, or None when the source is fine."""
    token, _, fragment = source.strip().partition(" ")
    match = re.fullmatch(r"(.+?):(\d+)", token)
    path, line = (match.group(1), int(match.group(2))) if match else (token, None)
    full = REPO / path
    if not full.exists():
        return f"missing {path}"
    if line is not None:
        text = lines_of(full)
        if line > len(text):
            return f"{path} has no line {line}"
        if fragment.strip() and fragment.strip() not in text[line - 1]:
            return f"{path}:{line} does not contain the cited heading"
    return None


def main() -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    data = json.loads(DATA.read_text(encoding="utf-8"))
    segments = data["segments"]
    failures = 0
    previous = None
    for seg in segments:
        problems: list[str] = []
        start, end = seg["from_update"], seg["to_update"]
        if end <= start:
            problems.append(f"to_update {end} is not after from_update {start}")
        if previous is None:
            link = "first segment"
        elif start == previous["to_update"]:
            link = f"follows {previous['id']}"
        elif seg.get("gap_explained_by"):
            link = f"gap after {previous['id']} (u{previous['to_update']} -> u{start}) explained"
        else:
            link = f"gap after {previous['id']} (u{previous['to_update']} -> u{start})"
            problems.append("gap not explained")
        sources = list(seg.get("sources", []))
        if not sources:
            problems.append("no sources")
        if seg.get("start_save"):
            sources.append(seg["start_save"])
        for source in sources:
            problem = check_source(source)
            if problem:
                problems.append(problem)
        status = "FAIL" if problems else "ok"
        failures += bool(problems)
        detail = f"; {'; '.join(problems)}" if problems else ""
        print(f"[{status:4}] {seg['id']:>3} u{start}->u{end} {seg['machine']}: "
              f"{link}; {len(sources)} paths checked{detail}")
        previous = seg
    extra = [data["final_model"]["path"], *data["final_model"].get("sources", [])]
    extra += [item["path"] for item in data.get("not_ancestors", [])]
    bad = [p for p in (check_source(s) for s in extra) if p]
    print(f"[{'FAIL' if bad else 'ok':4}] final model and side branches: {len(extra)} paths checked"
          + (f"; {'; '.join(bad)}" if bad else ""))
    failures += bool(bad)
    print(f"{len(segments)} segments, {failures} with problems")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
