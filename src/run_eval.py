"""step 10: run the variant in configs/base.yaml end to end and score it.

config -> encoder -> corpus vectors -> index -> search every query -> recall@k,
plus single-query latency (encode + search, what one user would wait).
default split is val (for tuning); --split test only for final numbers.
trained encoders are loaded from the checkpoint src/train.py saved.

run from the repo root: python src/run_eval.py [--encoder rnn] [--pooling max] [--distance dot] [--split test]
"""

import argparse
import hashlib
import json
import sys
import time

import numpy as np
import torch

from distances import NAMES
from config import load_config
from embeddings import load_embeddings
from encoders import bow, encode_texts
from evaluate import load_eval_set, recall_at_k
from indexes import INDEXES, make_index
from models import POOLINGS, build_model
from paths import RESULTS, VECTORS
from train import DEVICE, checkpoint_path

N_LATENCY = 200  # single queries timed for the latency numbers
ENC_BATCH = 1024  # questions per forward pass when encoding with a trained model


def make_encoder(cfg):
    """config -> function: list of texts -> [n, dim] float32 vectors."""
    name, tok = cfg["encoder"]["name"], cfg["tokenizer"]
    vocab, table = load_embeddings(tok)
    if name == "bow":
        return lambda texts: bow(*encode_texts(texts, vocab, tok), table)

    path = checkpoint_path(cfg)
    if not path.exists():
        raise SystemExit(f"no trained model at {path}; run python src/train.py --encoder {name}")
    ckpt = torch.load(path, map_location="cpu")
    keys = ["encoder", "pooling", "tokenizer"] + (["transformer"] if name == "transformer" else [])
    for key in keys:  # a model only fits the setup it was trained with
        if ckpt["config"].get(key) != cfg[key]:
            raise SystemExit(f"{path} was trained with {key}={ckpt['config'].get(key)}, config has {cfg[key]}")
    model = build_model(cfg, table).to(DEVICE)
    model.load_state_dict(ckpt["state_dict"])
    model.eval()

    def encode(texts):
        ids, lengths = encode_texts(texts, vocab, tok)
        ids, lengths = torch.from_numpy(ids).long(), torch.from_numpy(lengths).long()
        with torch.no_grad():
            return np.concatenate([model(ids[s:s + ENC_BATCH].to(DEVICE),
                                         lengths[s:s + ENC_BATCH].to(DEVICE)).cpu().numpy()
                                   for s in range(0, len(ids), ENC_BATCH)])
    return encode


def corpus_vectors(cfg, encode, texts):
    """encode the whole corpus once per trained model and cache it, so other
    distances / indexes / splits reuse the vectors. the file name holds a hash of
    every setting the vectors depend on; a retrained checkpoint invalidates it."""
    name = cfg["encoder"]["name"]
    keys = {key: cfg.get(key) for key in ("encoder", "pooling", "tokenizer", "transformer", "seed")}
    tag = hashlib.md5(json.dumps(keys, sort_keys=True).encode()).hexdigest()[:8]
    stem = "bow" if name == "bow" else checkpoint_path(cfg).stem
    path = VECTORS / f"{stem}_{tag}.npy"
    fresh = path.exists() and (name == "bow" or path.stat().st_mtime > checkpoint_path(cfg).stat().st_mtime)
    if fresh:
        vectors = np.load(path)
        if len(vectors) == len(texts):
            return vectors, f"cached {path}"
    vectors = encode(texts)
    VECTORS.mkdir(parents=True, exist_ok=True)
    np.save(path, vectors)
    return vectors, f"encoded, saved {path}"


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # questions hold symbols cp1252 can't print
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="variant file over base.yaml, e.g. configs/variants/encoder_gru.yaml")
    parser.add_argument("--encoder", help="override encoder.name from the config, e.g. rnn")
    parser.add_argument("--pooling", choices=POOLINGS, help="override pooling.name from the config")
    parser.add_argument("--distance", choices=NAMES, help="override distance.name from the config")
    parser.add_argument("--index", choices=list(INDEXES), help="override index.name from the config")
    parser.add_argument("--seed", type=int, help="override seed: which trained checkpoint to load")
    parser.add_argument("--split", default="val", choices=["val", "test"])
    args = parser.parse_args()
    split = args.split

    cfg = load_config(args.config)  # base.yaml, plus one variant file if given
    if args.encoder:
        cfg["encoder"]["name"] = args.encoder
    if args.pooling:
        cfg["pooling"]["name"] = args.pooling
    if args.distance:
        cfg["distance"]["name"] = args.distance
    if args.index:
        cfg["index"]["name"] = args.index
    if args.seed is not None:
        cfg["seed"] = args.seed
    k = cfg["eval"]["k"]
    enc, dist, idx = cfg["encoder"]["name"], cfg["distance"]["name"], cfg["index"]["name"]
    pooling = cfg["pooling"]["name"] if enc != "bow" else "n/a"
    print(f"variant: encoder={enc} pooling={pooling} distance={dist} index={idx} seed={cfg['seed']}   split={split}\n")

    encode = make_encoder(cfg)
    corpus, queries, relevant = load_eval_set(split)
    qids = list(corpus)

    te = time.perf_counter()
    vectors, how = corpus_vectors(cfg, encode, [corpus[q] for q in qids])
    row_of = {q: i for i, q in enumerate(qids)}
    t0 = time.perf_counter()
    index = make_index(idx, dist, cfg["index"].get(idx))
    index.build(vectors, qids)
    t1 = time.perf_counter()
    # queries are corpus questions: reuse their rows (+1: the query itself is in the corpus)
    top = index.search(vectors[[row_of[q] for q in queries]], k + 1)
    t2 = time.perf_counter()
    scanned = getattr(index, "scanned", len(qids))  # approximate indexes report it; brute force scores all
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

    print(f"corpus {len(qids):,} vectors: {how} ({t0 - te:.1f} s)")
    print(f"index built in {t1 - t0:.1f} s; "
          f"{len(queries):,} queries searched in {t2 - t1:.1f} s")
    print(f"recall@{k} ({split}): {recall:.4f}")
    print(f"vectors scored per query: {scanned:,.0f} of {len(qids):,}")
    print(f"latency per query: median {p50:.1f} ms, p95 {p95:.1f} ms "
          f"(budget {budget} ms: {'OK' if p95 < budget else 'OVER'})\n")

    # one json line per run, for the results table
    RESULTS.parent.mkdir(exist_ok=True)
    row = {"encoder": enc, "pooling": pooling, "distance": dist, "index": idx,
           "index_params": cfg["index"].get(idx, {}), "seed": cfg["seed"], "split": split, "device": str(DEVICE),
           "recall": round(recall, 4), "p50_ms": round(p50, 1), "p95_ms": round(p95, 1),
           "scanned": round(scanned), "encode_s": round(t0 - te, 1), "build_s": round(t1 - t0, 1), "search_s": round(t2 - t1, 1),
           "time": time.strftime("%Y-%m-%d %H:%M")}
    with open(RESULTS, "a") as f:
        f.write(json.dumps(row) + "\n")

    # one example: top 5 for the first query, correct answers marked
    q = queries[0]
    print(f"example query: {corpus[q]}")
    for rank, r in enumerate([r for r in top[0] if r != q][:5], 1):
        mark = "  <- correct" if r in relevant[q] else ""
        print(f"  {rank}. {corpus[r]}{mark}")


if __name__ == "__main__":
    main()
