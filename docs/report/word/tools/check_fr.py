"""Compare an English chunk and its French translation: numbers, structure, code spans.

Usage: python3 check_fr.py en.md fr.md   (exit status 1 when something differs)
"""
from __future__ import annotations

import re
import sys
from collections import Counter


def facts(text: str) -> dict[str, Counter]:
    lines = text.split("\n")
    return {
        "digit runs": Counter(re.findall(r"\d+", text)),
        "code spans": Counter(re.findall(r"`[^`]+`", text)),
        "headings (level)": Counter(len(m.group(1)) for line in lines
                                    if (m := re.match(r"^(#+) ", line))),
        "table rows": Counter({"rows": sum(line.startswith("|") for line in lines)}),
        "table cells": Counter(line.count("|") - line.count("\\|") for line in lines
                               if line.startswith("|")),
        "images": Counter(re.findall(r"\]\((figures/[^)]+)\)", text)),
        "bold spans": Counter({"n": len(re.findall(r"\*\*[^*]+\*\*", text))}),
    }


def main(en_path: str, fr_path: str) -> int:
    en = facts(open(en_path, encoding="utf-8").read())
    fr = facts(open(fr_path, encoding="utf-8").read())
    bad = 0
    for key in en:
        if en[key] != fr[key]:
            bad += 1
            missing = en[key] - fr[key]
            extra = fr[key] - en[key]
            print(f"{key}: missing in FR {dict(missing)}; extra in FR {dict(extra)}")
    print("OK" if not bad else f"{bad} difference(s)")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:3]))
