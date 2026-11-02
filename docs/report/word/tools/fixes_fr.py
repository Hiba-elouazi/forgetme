"""Harmonize terms across the translated chunks and apply French no-break spaces."""
from __future__ import annotations

import re
import sys

NBSP = " "
REPLACE = [
    ("critère préalable G1", "jalon G1"),
    ("par ascension de gradient", "par montée de gradient"),
    ("fondées sur l'ascension de gradient", "fondées sur la montée de gradient"),
    ("log(1 + perte)", "log(1 + loss)"),
    ("pas avec confiance", "pas en intervalle de confiance"),
    ("la méthode d'extension", "la méthode facultative"),
    ("comme méthode d'extension", "comme méthode facultative"),
    ("au titre de la clause d'extension de la\nproposition", "au titre de la clause de la\nproposition sur les objectifs facultatifs"),
]


def typography(text: str) -> str:
    """No-break space before ; : ! ? % » and after «, outside code, raw blocks and URLs."""
    out, in_fence = [], False
    for line in text.split("\n"):
        if line.startswith("```"):
            in_fence = not in_fence
            out.append(line)
            continue
        if in_fence or line.startswith("lang:") or line.startswith("---"):
            out.append(line)
            continue
        parts = re.split(r"(`[^`]*`|\]\([^)]*\)|\{[^}]*\})", line)
        for i in range(0, len(parts), 2):
            p = parts[i]
            p = re.sub(r" ([;:!?%»])", NBSP + r"\1", p)
            p = re.sub(r"(\d)([%])", r"\1" + NBSP + r"\2", p)
            p = p.replace("« ", "«" + NBSP)
            parts[i] = p
        out.append("".join(parts))
    return "\n".join(out)


def main(src: str, dst: str) -> None:
    text = open(src, encoding="utf-8").read()
    for old, new in REPLACE:
        n = text.count(old)
        assert n >= 1, old
        text = text.replace(old, new)
    text = typography(text)
    open(dst, "w", encoding="utf-8").write(text)


if __name__ == "__main__":
    main(*sys.argv[1:3])
