"""step 18: live demo, one query, top 5 from two encoders side by side.

uses the cached corpus vectors of each model (built by run_eval), so only the query is
encoded. the index and distance come from the config (or --config / --index).

run from the repo root:
    python src/demo.py "How can I learn Python fast?"
    python src/demo.py "How do I lose weight?" --encoders lstm transformer --index hnsw
"""

import argparse
import sys
import textwrap
import time

from config import load_config
from evaluate import load_eval_set
from indexes import INDEXES, make_index
from run_eval import corpus_vectors, make_encoder

WIDTH = 52  # characters per column


def top5(cfg, corpus, qids, query):
    """-> list of (question text, ms for encode + search)."""
    encode = make_encoder(cfg)
    vectors, _ = corpus_vectors(cfg, encode, [corpus[q] for q in qids])
    name = cfg["index"]["name"]
    index = make_index(name, cfg["distance"]["name"], cfg["index"].get(name))
    index.build(vectors, qids)
    t0 = time.perf_counter()
    top = index.search(encode([query]), 5)[0]
    ms = (time.perf_counter() - t0) * 1000
    return [corpus[q] if q in corpus else "-" for q in top], ms


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("query")
    parser.add_argument("--encoders", nargs=2, default=["lstm", "bow"])
    parser.add_argument("--config", help="variant file over base.yaml")
    parser.add_argument("--index", choices=list(INDEXES))
    args = parser.parse_args()

    corpus, _, _ = load_eval_set("test")  # corpus = all 537,931 questions
    qids = list(corpus)
    columns = []
    for enc in args.encoders:
        cfg = load_config(args.config)
        cfg["encoder"]["name"] = enc
        if args.index:
            cfg["index"]["name"] = args.index
        results, ms = top5(cfg, corpus, qids, args.query)
        title = f"{enc} + {cfg['pooling']['name'] if enc != 'bow' else 'mean'} | {cfg['index']['name']} | {ms:.1f} ms"
        columns.append((title, results))

    print(f"\nquery: {args.query}\n")
    print(f"{columns[0][0]:<{WIDTH}}  |  {columns[1][0]}")
    print("-" * (2 * WIDTH + 5))
    for rank in range(5):
        left = textwrap.wrap(f"{rank + 1}. {columns[0][1][rank]}", WIDTH) or [""]
        right = textwrap.wrap(f"{rank + 1}. {columns[1][1][rank]}", WIDTH) or [""]
        for i in range(max(len(left), len(right))):
            l = left[i] if i < len(left) else ""
            r = right[i] if i < len(right) else ""
            print(f"{l:<{WIDTH}}  |  {r}")


if __name__ == "__main__":
    main()
