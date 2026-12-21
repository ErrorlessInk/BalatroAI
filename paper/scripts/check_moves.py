"""Shortening of 12-14: compare each old section file with its appendix copy, word by word.

Prints, for each pair, the old words that are not carried over verbatim and what stands in their
place. Expected differences: headings and labels, "this section" read as "this appendix",
references to parts that moved, the floats that stay in the main text, and the AlphaDefect
sentence that stays in the main system section. Run: python paper/scripts/check_moves.py
"""
import difflib
import subprocess
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]
def show(rp):
    return subprocess.run(["git", "show", rp], cwd=ROOT, capture_output=True, check=True).stdout.decode("utf-8").replace("\r\n", "\n")
def cur(p):
    return (ROOT / p).read_text(encoding="utf-8").replace("\r\n", "\n")
pairs = [
    ("39ab35d:paper/sections/setting.tex", "paper/sections/app_system.tex"),
    ("39ab35d:paper/sections/system.tex", "paper/sections/app_system.tex"),
    ("39ab35d:paper/sections/evaluation.tex", "paper/sections/app_evaluation.tex"),
    ("dd7669b:paper/sections/learning.tex", "paper/sections/app_learning.tex"),
    ("dd7669b:paper/sections/luck.tex", "paper/sections/app_luck.tex"),
    ("45fcff2:paper/sections/results.tex", "paper/sections/app_results.tex"),
    ("45fcff2:paper/sections/search.tex", "paper/sections/app_search.tex"),
    ("45fcff2:paper/sections/analysis.tex", "paper/sections/app_analysis.tex"),
    ("45fcff2:paper/sections/negative.tex", "paper/sections/app_negative.tex"),
]
for old, new in pairs:
    a = show(old).split()
    b = " ".join(cur(f) for f in new.split("+")).split()
    sm = difflib.SequenceMatcher(None, a, b, autojunk=False)
    missing = []
    for tag, i1, i2, j1, j2 in sm.get_opcodes():
        if tag in ("replace", "delete"):
            missing.append((" ".join(a[i1:i2])[:160], " ".join(b[j1:j2])[:160]))
    print("==", old, "->", new, "old words not carried verbatim:", sum(len(x[0].split()) for x in missing))
    for o, n in missing:
        print("   OLD:", o)
        print("   NEW:", n)

# The old appendix was split in another order (surgery to A, lineage to C, forks stay, the table of
# changes to I), so it is checked paragraph by paragraph: each old paragraph must occur in one of the
# new files, with white space normalised.
old_app = show("39ab35d:paper/sections/appendix.tex")
new_all = " ".join(" ".join(cur(f).split()) for f in (
    "paper/sections/app_system.tex", "paper/sections/app_learning.tex",
    "paper/sections/appendix.tex", "paper/sections/app_negative.tex"))
paras = [" ".join(x.split()) for x in old_app.split("\n\n") if x.strip()]
absent = [x for x in paras if x not in new_all]
print("== 39ab35d:paper/sections/appendix.tex -> A, C, E, I: paragraphs not found verbatim:", len(absent), "of", len(paras))
for x in absent:
    print("   OLD:", x[:200])
