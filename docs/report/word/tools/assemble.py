"""Assemble the final report (English) from the section drafts, without draft notes."""
from __future__ import annotations

import re
import sys
from pathlib import Path

SRC = Path(sys.argv[1])
OUT = Path(sys.argv[2])

# (file, numbered title, heading level of the file's own title)
ORDER = [
    ("abstract.md", "Abstract", None),
    ("introduction.md", "1. Introduction", 1),
    ("related_work.md", "2. Related work", 1),
    ("methods.md", "3. Methods", 1),
    ("evaluation.md", "4. Evaluation protocol", 1),
    (None, "5. Results", 1),
    ("privacy.md", "5.1 Privacy and utility (RQ1-RQ4, RQ6)", 2),
    ("cost.md", "5.2 Cost (RQ5)", 2),
    ("mrs_validation.md", "5.3 MRS validation (H7a-H7d) and the pre-registered criterion", 2),
    ("limitations.md", "6. Limitations", 1),
    ("conclusion.md", "7. Conclusion", 1),
]

TAGS = [
    r"\s*\[(?:H7a )?pending #\d+(?:,? (?:and )?#\d+)*(?:; H7b on main, #\d+)?\]",
    r"\s*\[pending\]",
    r"\s*\[unmerged PR #\d+[^\]]*\]",
    r"\s*\(on #\d+, not merged\)",
]


def body(text: str) -> list[str]:
    """Drop the file's title line and the draft paragraph right under it."""
    lines = text.splitlines()
    assert lines[0].startswith("# "), lines[0]
    lines = lines[1:]
    while lines and not lines[0].strip():
        lines.pop(0)
    if lines and lines[0].startswith(("Draft of", "Numbers come from", "Numbers below")):
        while lines and lines[0].strip():
            lines.pop(0)
    return lines


def clean(s: str) -> str:
    for t in TAGS:
        s = re.sub(t, "", s)
    return s


def main() -> None:
    out = ["---", "title: \"ForgetMe: when to stop unlearning\"",
           "subtitle: \"A retrain-free stopping rule, audited against retraining oracles\"",
           "author: [Hiba El Ouazi, Nourhane Elhouari]", "lang: en", "---", ""]
    for name, title, level in ORDER:
        if name is None:
            out += [f"# {title}", ""]
            continue
        lines = body((SRC / name).read_text(encoding="utf-8"))
        if level is None:
            out += [f"# {title} {{-}}", ""]
        else:
            out += ["#" * level + f" {title}", ""]
            shift = level - 1
            lines = [("#" * shift + ln) if ln.startswith("## ") else ln for ln in lines]
        out += [clean(ln) for ln in lines] + [""]
    OUT.write_text("\n".join(out) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
