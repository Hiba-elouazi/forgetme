"""Where each stored result ran (proposal 12.2: "the environment is recorded").

Owner: Nourhane (proposal 12.2).

Runner, timing and rescore rows carry an `env` record written by
`evaluation.cost.environment` (OS, processor, Python, torch, threads). This summary groups
the stored rows by that record and says how many rows carry one. Rows without a record
(stopping arms and curves, per-example E4 rows, dev tuning, H7a) are listed by source
rather than hidden.
"""

from __future__ import annotations

from collections import Counter, defaultdict

FIELDS = ("system", "processor", "python", "torch", "threads")
HEADER = ("OS", "Processor", "Python", "torch", "Threads")


def _key(env: dict) -> tuple[str, ...]:
    return tuple(str(env.get(f, "?")) for f in FIELDS)


def _sources(counts: Counter) -> str:
    return ", ".join(f"{s} ({n})" for s, n in sorted(counts.items()))


def report(rows: dict[str, list[dict]]) -> str:
    """Markdown: one row per environment, with the sources (and row counts) that ran there."""
    by_env: dict[tuple[str, ...], Counter] = defaultdict(Counter)
    without: Counter = Counter()
    for source, source_rows in rows.items():
        for r in source_rows:
            env = r.get("env")
            if isinstance(env, dict):
                by_env[_key(env)][source] += 1
            else:
                without[source] += 1
    lines = ["# Where the stored results ran (proposal 12.2)", "",
             "Every row that records its environment (`evaluation.cost.environment`: OS, "
             "processor, Python, torch, threads), grouped by that record, with the sources and "
             "row counts that ran there. Rebuilt from `results/results.parquet`.", "",
             "| " + " | ".join(HEADER) + " | Sources (rows) |",
             "| " + " | ".join("---" for _ in HEADER) + " | --- |"]
    for key in sorted(by_env, key=lambda k: (-sum(by_env[k].values()), k)):
        lines.append("| " + " | ".join(key) + f" | {_sources(by_env[key])} |")
    machines: dict[str, set] = defaultdict(set)
    for key, counts in by_env.items():
        for s in counts:
            machines[s].add(key)
    split = sorted(s for s, keys in machines.items() if len(keys) > 1)
    recorded = sum(sum(c.values()) for c in by_env.values())
    total = recorded + sum(without.values())
    lines += ["", f"{recorded:,} of {total:,} rows carry an environment record; the historical "
              "sources that `build` sets aside are not counted."]
    if split:
        lines.append("Sources whose rows come from more than one environment record: "
                     + ", ".join(split) + ".")
    if without:
        n = len(without)
        lines.append(f"No environment record ({n} source{'s' if n != 1 else ''}, "
                     f"{sum(without.values())} rows): {_sources(without)}.")
    return "\n".join(lines) + "\n"
