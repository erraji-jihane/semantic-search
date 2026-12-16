"""step 16: results/runs.jsonl -> results/RESULTS.md, one table per swappable part.

each table changes one part and keeps the others at the default
(lstm encoder, mean pooling, cosine, brute force). recall is mean +- std over
the seeds that were run (sample std, n - 1); latency is the mean of the
per-run median and p95. if a variant was run twice, the latest run counts.

run from the repo root: python src/summarize.py [--split test]
"""

import argparse
import json
from collections import defaultdict

import numpy as np

from paths import RESULTS

KEY = ("encoder", "pooling", "distance", "index", "seed", "split")
TABLES = [  # title, the part that changes, the other parts fixed
    ("encoder", "encoder", {"distance": "cosine", "index": "brute_force"}),
    ("pooling (lstm)", "pooling", {"encoder": "lstm", "distance": "cosine", "index": "brute_force"}),
    ("distance", "distance", {"index": "brute_force"}),
    ("index (lstm, cosine)", "index", {"encoder": "lstm", "pooling": "mean", "distance": "cosine"}),
    ("index (lstm, max pooling, cosine)", "index", {"encoder": "lstm", "pooling": "max", "distance": "cosine"}),
]


def load(split):
    """latest run per (variant, seed) of one split."""
    latest = {}
    with open(RESULTS) as f:
        for line in f:
            row = json.loads(line)
            if row["split"] == split:
                latest[tuple(row[k] for k in KEY)] = row
    return list(latest.values())


def fmt(values, digits=4):
    """mean +- std over seeds; a single seed prints without std."""
    if len(values) == 1:
        return f"{values[0]:.{digits}f}"
    return f"{np.mean(values):.{digits}f} ± {np.std(values, ddof=1):.{digits}f}"


def table(rows, part, fixed):
    """markdown rows: one per variant of `part`, seeds pooled."""
    groups = defaultdict(list)
    for r in rows:
        if all(r[k] == v for k, v in fixed.items()):
            if part == "pooling" and r["encoder"] == "bow":
                continue
            if part == "encoder" and r["encoder"] != "bow" and r["pooling"] != "mean":
                continue
            if part == "distance" and (r["encoder"] not in ("bow", "lstm") or
                                       (r["encoder"] == "lstm" and r["pooling"] != "mean")):
                continue
            name = r[part] if part != "distance" else f"{r['encoder']} + {r['distance']}"
            groups[name].append(r)
    lines = [f"| {part} | recall@10 | seeds | median ms | p95 ms | vectors scored |",
             "|---|---|---|---|---|---|"]
    for name, rs in sorted(groups.items(), key=lambda kv: -np.mean([r["recall"] for r in kv[1]])):
        lines.append(f"| {name} | {fmt([r['recall'] for r in rs])} | {len(rs)} | "
                     f"{np.mean([r['p50_ms'] for r in rs]):.1f} | {np.mean([r['p95_ms'] for r in rs]):.1f} | "
                     f"{np.mean([r.get('scanned', 0) for r in rs]):,.0f} |")
    return lines


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="test", choices=["val", "test"])
    split = parser.parse_args().split
    rows = load(split)
    out = [f"# results ({split} split, recall@10, latency = encode + search of one query)", ""]
    for title, part, fixed in TABLES:
        out += [f"## {title}", ""] + table(rows, part, fixed) + [""]
    text = "\n".join(out)
    path = RESULTS.parent / ("RESULTS.md" if split == "test" else f"RESULTS_{split}.md")
    path.write_text(text, encoding="utf-8")
    print(text)
    print(f"saved {path}")


if __name__ == "__main__":
    main()
