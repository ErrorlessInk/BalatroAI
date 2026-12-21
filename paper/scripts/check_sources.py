"""Checks of the manuscript's sources that need no TeX engine.

    python paper/scripts/check_sources.py

It reads paper/main.tex, paper/sections/*.tex, the generated tables paper/data/*.tex and
paper/refs.bib and reports:
labels that are referenced but not defined, citation keys that are cited but not in the
bibliography, bibliography keys that are defined twice, unbalanced braces, unbalanced
environments and characters outside ASCII. The exit code is 1 when anything is found.
"""
from __future__ import annotations

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def strip_comments(text: str) -> str:
    lines = []
    for line in text.split("\n"):
        cut = re.search(r"(?<!\\)%", line)
        lines.append(line[: cut.start()] if cut else line)
    return "\n".join(lines)


def main() -> int:
    files = [ROOT / "main.tex"] + sorted((ROOT / "sections").glob("*.tex"))
    files += sorted((ROOT / "data").glob("*.tex"))
    bib = (ROOT / "refs.bib").read_text(encoding="utf-8")
    keys = re.findall(r"^@\w+\{([^,\s]+),", bib, flags=re.M)
    problems: list[str] = []
    twice = sorted({k for k in keys if keys.count(k) > 1})
    if twice:
        problems.append(f"bibliography keys defined twice: {twice}")
    labels: set[str] = set()
    refs: set[str] = set()
    cites: set[str] = set()
    for path in files:
        raw = path.read_text(encoding="utf-8")
        for number, line in enumerate(raw.split("\n"), 1):
            if any(ord(ch) > 127 for ch in line):
                problems.append(f"{path.name}:{number}: character outside ASCII")
        text = strip_comments(raw)
        labels.update(re.findall(r"\\label\{([^}]+)\}", text))
        refs.update(re.findall(r"\\(?:eq)?ref\{([^}]+)\}", text))
        for group in re.findall(r"\\cite[tp]?\*?(?:\[[^\]]*\])*\{([^}]+)\}", text):
            cites.update(key.strip() for key in group.split(","))
        plain = text.replace("\\{", "").replace("\\}", "")
        if plain.count("{") != plain.count("}"):
            problems.append(f"{path.name}: braces {plain.count('{')} open, {plain.count('}')} close")
        stack: list[str] = []
        for kind, name in re.findall(r"\\(begin|end)\{([^}]+)\}", text):
            if kind == "begin":
                stack.append(name)
            elif not stack or stack.pop() != name:
                problems.append(f"{path.name}: \\end{{{name}}} without its \\begin")
        if stack:
            problems.append(f"{path.name}: environments left open: {stack}")
    for number, line in enumerate(bib.split("\n"), 1):
        if any(ord(ch) > 127 for ch in line):
            problems.append(f"refs.bib:{number}: character outside ASCII")
    missing_labels = sorted(refs - labels)
    missing_keys = sorted(cites - set(keys))
    if missing_labels:
        problems.append(f"labels referenced but not defined: {missing_labels}")
    if missing_keys:
        problems.append(f"citation keys not in refs.bib: {missing_keys}")
    print(f"checked {len(files)} files, {len(labels)} labels, {len(cites)} cited keys, {len(keys)} bibliography entries")
    print("not cited:", sorted(set(keys) - cites))
    for line in problems:
        print("PROBLEM", line)
    if not problems:
        print("no problems")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
