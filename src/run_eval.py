"""step 10: run the variant in configs/base.yaml end to end and score it.

config -> encoder -> corpus vectors -> index -> search every query -> recall@k,
plus single-query latency (encode + search, what one user would wait).
default split is val (for tuning); --split test only for final numbers.

run from the repo root: python src/run_eval.py [--split test]
"""

import argparse
import time

import numpy as np
import yaml

from embeddings import load_embeddings
from encoders import bow, encode_texts
from evaluate import load_eval_set, recall_at_k
from indexes import make_index
from paths import CONFIG

N_LATENCY = 200  # single queries timed for the latency numbers


def make_encoder(cfg):
    """config -> function: list of texts -> [n, dim] vectors."""
    name = cfg["encoder"]["name"]
    if name != "bow":
        raise NotImplementedError(f"encoder {name!r} not built yet; available: ['bow']")
    vocab, table = load_embeddings(cfg["tokenizer"])
    return lambda texts: bow(*encode_texts(texts, vocab, cfg["tokenizer"]), table)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--split", default="val", choices=["val", "test"])
    split = parser.parse_args().split

    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    k = cfg["eval"]["k"]
    enc, dist, idx = cfg["encoder"]["name"], cfg["distance"]["name"], cfg["index"]["name"]
    print(f"variant: encoder={enc} distance={dist} index={idx}   split={split}\n")

    encode = make_encoder(cfg)
    corpus, queries, relevant = load_eval_set(split)
    qids = list(corpus)

    t0 = time.perf_counter()
    index = make_index(idx, dist)
    index.build(encode([corpus[q] for q in qids]), qids)
    t1 = time.perf_counter()
    top = index.search(encode([corpus[q] for q in queries]), k + 1)  # +1: the query itself is in the corpus
    t2 = time.perf_counter()
    recall = recall_at_k(dict(zip(queries, top.tolist())), relevant, k)

    # latency: one query at a time, encode + search
    rng = np.random.default_rng(0)
    times = []
    for q in rng.choice(queries, N_LATENCY, replace=False):
        start = time.perf_counter()
        index.search(encode([corpus[q]]), k + 1)
        times.append((time.perf_counter() - start) * 1000)
    p50, p95 = np.percentile(times, [50, 95])
    budget = cfg["eval"]["latency_budget_ms"]

    print(f"corpus {len(qids):,} encoded + indexed in {t1 - t0:.1f} s; "
          f"{len(queries):,} queries searched in {t2 - t1:.1f} s")
    print(f"recall@{k} ({split}): {recall:.4f}")
    print(f"latency per query: median {p50:.1f} ms, p95 {p95:.1f} ms "
          f"(budget {budget} ms: {'OK' if p95 < budget else 'OVER'})\n")

    # one example: top 5 for the first query, correct answers marked
    q = queries[0]
    print(f"example query: {corpus[q]}")
    for rank, r in enumerate([r for r in top[0] if r != q][:5], 1):
        mark = "  <- correct" if r in relevant[q] else ""
        print(f"  {rank}. {corpus[r]}{mark}")


if __name__ == "__main__":
    main()
