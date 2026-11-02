"""The tracked results store, results/results.parquet (proposal 8.3, 8.4 rule 6). Owner: Hiba (H7).

    python -m forgetme.reporting.store            # fold results/*.jsonl into the store
    python -m forgetme.reporting.store --only e4_ensembles_h7b   # just these sources

Every run appends JSON lines to results/<name>.jsonl, which stays local (git-ignored).
The store keeps them in one tracked file, so a fresh clone can rebuild every summary and
figure without the models (`python -m forgetme.reporting.build`). One record per line:
`source` (the file's stem), `line` (its position) and `row` (the line itself, verbatim).
Rows stay JSON because their columns differ by experiment and change with the code
version; storing them verbatim makes the store lossless.

Collecting replaces a source as a whole and keeps the sources this machine does not
have, so each laptop adds its own runs (E1/E2 from the timing laptop, E5 from wherever
it ran) without deleting the other's.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

STORE = "results.parquet"


def collect(results: str | Path, only: list[str] | None = None) -> Path:
    """Write results/<STORE> from results/*.jsonl and the sources only the store has.

    `only`: fold in just these sources (file stems), e.g. on a machine whose other local
    files must not replace the store's rows from the timing laptop.
    """
    results = Path(results)
    store = results / STORE
    local = sorted(p for p in results.glob("*.jsonl") if only is None or p.stem in only)
    if only is not None and len(local) < len(set(only)):
        found = {p.stem for p in local}
        raise FileNotFoundError(f"no results/<source>.jsonl for {sorted(set(only) - found)}")
    frames = []
    if store.exists():
        old = pd.read_parquet(store)
        frames.append(old[~old["source"].isin({p.stem for p in local})])
    for path in local:
        lines = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for i, line in enumerate(lines):
            try:
                json.loads(line)
            except json.JSONDecodeError as err:  # e.g. a run killed mid-write
                raise ValueError(f"{path.name}, line {i + 1}: not JSON ({err})") from err
        frames.append(pd.DataFrame({"source": path.stem, "line": range(len(lines)),
                                    "row": lines}))
    df = pd.concat(frames, ignore_index=True) if frames else \
        pd.DataFrame({"source": [], "line": [], "row": []})
    df = df.astype({"source": str, "line": "int64", "row": str})
    df.sort_values(["source", "line"]).to_parquet(store, index=False)
    return store


def sources(results: str | Path) -> list[str]:
    store = Path(results) / STORE
    return sorted(pd.read_parquet(store, columns=["source"])["source"].unique()) \
        if store.exists() else []


def read(results: str | Path, source: str) -> list[dict]:
    """The rows of one source, in their original order ([] if the store lacks it)."""
    store = Path(results) / STORE
    if not store.exists():
        return []
    df = pd.read_parquet(store, filters=[("source", "==", source)])
    return [json.loads(r) for r in df.sort_values("line")["row"]]


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--results", default="results")
    p.add_argument("--only", nargs="+", default=None,
                   help="fold in only these sources (jsonl stems); the rest stays as stored")
    args = p.parse_args(argv)
    store = collect(args.results, args.only)
    for s in sources(args.results):
        print(f"{s:<28} {len(read(args.results, s)):>5} rows")
    print(f"-> {store}")


if __name__ == "__main__":
    main()
