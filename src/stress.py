"""step 17: stress tests on the test split, seed-0 models, cosine unless stated.

shuffle   word order shuffled inside every query (corpus untouched) -> recall drop;
          per-query recall + query length saved for the length buckets
distances cosine / dot / euclidean on raw and on unit-length vectors -> top-10 overlap
swap      transformer-built index queried with gru vectors (same 256 dims), then with
          gru vectors rotated into transformer space (procrustes fit on train questions)
scaling   corpus 10k -> 538k: brute force vs hnsw build time, memory, latency, recall
curves    encoder x index sweep (ivf nprobe, hnsw ef_search, lsh bits/tables)
          -> recall@10 vs latency (encode + search of one query)

results go to results/stress/<name>.json (+ per_query.npz for shuffle).
run from the repo root: python src/stress.py shuffle distances swap scaling curves [--quick]
"""

import argparse
import json
import sys
import time

import numpy as np
import pandas as pd
import yaml

from distances import normalize
from evaluate import load_eval_set
from indexes import make_index
from paths import CONFIG, RESULTS, SPLIT_TSV
from run_eval import corpus_vectors, make_encoder
from tokenizer import tokenize

OUT = RESULTS.parent / "stress"
K = 10
N_LAT = 200  # single queries timed per latency number
ENCODERS = [("bow", "mean"), ("rnn", "mean"), ("lstm", "mean"), ("gru", "mean"),
            ("transformer", "mean"), ("lstm", "last"), ("lstm", "max")]


class Setup:
    """test queries + corpus, shared by every experiment."""

    def __init__(self, quick):
        with open(CONFIG) as f:
            self.base = yaml.safe_load(f)
        self.corpus, queries, self.relevant = load_eval_set("test")
        self.qids = list(self.corpus)
        self.row_of = {q: i for i, q in enumerate(self.qids)}
        if quick:  # smoke test: 500 queries
            queries = queries[:500]
        self.queries = queries
        self.qrows = np.array([self.row_of[q] for q in queries])
        tok = self.base["tokenizer"]
        self.lengths = np.array([min(len(tokenize(self.corpus[q], tok["lowercase"])), tok["max_len"])
                                 for q in queries])

    def cfg(self, enc, pooling):
        cfg = json.loads(json.dumps(self.base))  # deep copy
        cfg["encoder"]["name"], cfg["pooling"]["name"], cfg["seed"] = enc, pooling, 0
        return cfg

    def model(self, enc, pooling):
        """-> (corpus vectors [n, d], encode function)."""
        cfg = self.cfg(enc, pooling)
        encode = make_encoder(cfg)
        vectors, _ = corpus_vectors(cfg, encode, [self.corpus[q] for q in self.qids])
        return vectors, encode

    def per_query(self, top):
        """[nq, k+1] qids -> per-query recall@10 (the query itself dropped)."""
        out = np.empty(len(self.queries))
        for i, (q, row) in enumerate(zip(self.queries, top)):
            got = [r for r in row if r != q][:K]
            rel = self.relevant[q]
            out[i] = len(set(got) & rel) / min(len(rel), K)
        return out


class Exact:
    """exact cosine top-k with faiss IndexFlatIP on unit vectors: same result as our
    BruteForce, faster for 15k queries. latency numbers still use BruteForce."""

    def __init__(self, vectors, qids):
        import faiss
        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(normalize(vectors).astype(np.float32))
        self.qids = np.asarray(qids)

    def search(self, queries, k):
        _, ids = self.index.search(normalize(np.asarray(queries, dtype=np.float32)), k)
        return np.where(ids >= 0, self.qids[np.maximum(ids, 0)], -1)


def save(name, obj):
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, indent=1))
    print(f"saved {OUT / name}.json", flush=True)


def shuffled_text(text, rng, lowercase):
    """same tokens, random order (joined by spaces: re-tokenizes to the same tokens)."""
    toks = tokenize(text, lowercase)
    rng.shuffle(toks)
    return " ".join(toks)


def exp_shuffle(s):
    rng = np.random.default_rng(0)
    lc = s.base["tokenizer"]["lowercase"]
    shuffled = [shuffled_text(s.corpus[q], rng, lc) for q in s.queries]
    summary, arrays = {}, {"lengths": s.lengths}
    for enc, pooling in ENCODERS:
        t0 = time.perf_counter()
        x, encode = s.model(enc, pooling)
        index = Exact(x, s.qids)
        normal = s.per_query(index.search(x[s.qrows], K + 1))
        shuf = s.per_query(index.search(encode(shuffled), K + 1))
        name = enc if pooling == "mean" else f"{enc}_{pooling}"
        arrays[name], arrays[name + "_shuffled"] = normal, shuf
        summary[name] = {"recall": round(normal.mean(), 4), "shuffled": round(shuf.mean(), 4),
                         "drop": round(normal.mean() - shuf.mean(), 4)}
        print(f"{name:<16} recall {normal.mean():.4f}  shuffled {shuf.mean():.4f}  "
              f"({time.perf_counter() - t0:.0f} s)", flush=True)
    save("shuffle", summary)
    np.savez_compressed(OUT / "per_query.npz", **arrays)


def topk_rows(scores, k):
    """[b, n] -> [b, k] column ids, best first."""
    top = np.argpartition(-scores, k - 1, axis=1)[:, :k]
    order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
    return np.take_along_axis(top, order, axis=1)


def exp_distances(s):
    """all three distances from one matrix product per batch, raw and unit-length."""
    out = {}
    for enc in ["bow", "lstm"]:
        x, _ = s.model(enc, "mean")
        for space in ["raw", "unit"]:
            xs = normalize(x) if space == "unit" else x
            qs = xs[s.qrows]
            x_sq, xn = (xs ** 2).sum(1), np.linalg.norm(xs, axis=1)
            tops = {d: [] for d in ("cosine", "dot", "euclidean")}
            for b in range(0, len(qs), 128):
                q = qs[b:b + 128]
                dot = q @ xs.T
                q_sq, qn = (q ** 2).sum(1)[:, None], np.linalg.norm(q, axis=1)[:, None]
                rows = s.qrows[b:b + 128]
                for d, sc in [("dot", dot), ("cosine", dot / np.maximum(qn * xn[None, :], 1e-12)),
                              ("euclidean", 2 * dot - x_sq[None, :] - q_sq)]:
                    sc[np.arange(len(q)), rows] = -np.inf  # drop the query itself
                    tops[d].append(topk_rows(sc, K))
            tops = {d: np.concatenate(v) for d, v in tops.items()}
            qid_arr = np.asarray(s.qids)
            res = {d: round(s.per_query(np.column_stack([qid_arr[t], np.full(len(t), -1)])).mean(), 4)
                   for d, t in tops.items()}
            for a, b in [("cosine", "dot"), ("cosine", "euclidean"), ("dot", "euclidean")]:
                same_set = np.mean([set(u) == set(v) for u, v in zip(tops[a], tops[b])])
                same_order = np.mean(np.all(tops[a] == tops[b], axis=1))
                res[f"{a}={b}"] = {"same_set": round(same_set, 4), "same_order": round(same_order, 4)}
            out[f"{enc}_{space}"] = res
            print(enc, space, res, flush=True)
    save("distances", out)


def exp_swap(s):
    """transformer index, gru queries: raw, then rotated with orthogonal procrustes."""
    xt, _ = s.model("transformer", "mean")
    xg, _ = s.model("gru", "mean")
    index = Exact(xt, s.qids)
    out = {"transformer_queries": round(s.per_query(index.search(xt[s.qrows], K + 1)).mean(), 4),
           "gru_queries": round(s.per_query(index.search(xg[s.qrows], K + 1)).mean(), 4)}
    # rotation fitted on train questions only: w = argmin ||g w - t||, w orthogonal
    df = pd.read_csv(SPLIT_TSV, sep="\t", keep_default_na=False)
    train = df[df["split"] == "train"]
    train_q = sorted(set(train["qid1"]) | set(train["qid2"]))
    fit = np.random.default_rng(0).choice([s.row_of[q] for q in train_q], 50000, replace=False)
    g, t = normalize(xg[fit]), normalize(xt[fit])
    u, _, vt = np.linalg.svd(g.T @ t)
    w = (u @ vt).astype(np.float32)
    out["gru_queries_rotated"] = round(s.per_query(index.search(normalize(xg[s.qrows]) @ w, K + 1)).mean(), 4)
    # how far apart the two spaces are: cosine between a question's gru and transformer vector
    sample = np.random.default_rng(1).choice(len(s.qids), 20000, replace=False)
    out["cos_same_question_raw"] = round(float((normalize(xg[sample]) * normalize(xt[sample])).sum(1).mean()), 4)
    out["cos_same_question_rotated"] = round(float(((normalize(xg[sample]) @ w) * normalize(xt[sample])).sum(1).mean()), 4)
    print(out, flush=True)
    save("swap", out)


def latency_ms(fn, queries):
    times = []
    for q in queries:
        t0 = time.perf_counter()
        fn(q)
        times.append((time.perf_counter() - t0) * 1000)
    return float(np.median(times)), float(np.percentile(times, 95))


def exp_scaling(s):
    """lstm vectors, random corpus subsets of growing size. measures cost (build time,
    memory, search latency without encoding) and hnsw recall against exact search on the
    same subset, for 1000 test queries."""
    import faiss
    x, _ = s.model("lstm", "mean")
    x = normalize(x).astype(np.float32)
    rng = np.random.default_rng(0)
    qv = x[rng.choice(s.qrows, 1000, replace=False)]
    params = s.base["index"]["hnsw"]
    out = []
    for n in [10_000, 30_000, 100_000, 300_000, len(x)]:
        sub = x[np.sort(rng.choice(len(x), n, replace=False))] if n < len(x) else x
        flat = faiss.IndexFlatIP(sub.shape[1])
        t0 = time.perf_counter(); flat.add(sub); flat_build = time.perf_counter() - t0
        hnsw = faiss.IndexHNSWFlat(sub.shape[1], params["m"], faiss.METRIC_INNER_PRODUCT)
        hnsw.hnsw.efConstruction = params["ef_construction"]
        t0 = time.perf_counter(); hnsw.add(sub); hnsw_build = time.perf_counter() - t0
        hnsw.hnsw.efSearch = params["ef_search"]
        _, exact = flat.search(qv, K)
        _, approx = hnsw.search(qv, K)
        overlap = np.mean([len(set(a) & set(e)) / K for a, e in zip(approx, exact)])
        lat_q = qv[:N_LAT]
        bf = latency_ms(lambda q: flat.search(q[None], K), lat_q)
        hn = latency_ms(lambda q: hnsw.search(q[None], K), lat_q)
        row = {"n": n, "brute_build_s": round(flat_build, 2), "hnsw_build_s": round(hnsw_build, 1),
               "brute_mb": round(sub.nbytes / 1e6, 1),
               "hnsw_mb": round(len(faiss.serialize_index(hnsw)) / 1e6, 1),
               "brute_ms": round(bf[0], 3), "brute_p95_ms": round(bf[1], 3),
               "hnsw_ms": round(hn[0], 3), "hnsw_p95_ms": round(hn[1], 3),
               "hnsw_recall_vs_exact": round(float(overlap), 4)}
        out.append(row)
        print(row, flush=True)
    save("scaling", out)


SWEEP = [("brute_force", {}),
         ("faiss_ivf", {"nlist": 1024, "nprobe": 1}), ("faiss_ivf", {"nlist": 1024, "nprobe": 4}),
         ("faiss_ivf", {"nlist": 1024, "nprobe": 16}), ("faiss_ivf", {"nlist": 1024, "nprobe": 64}),
         ("hnsw", {"ef_search": 16}), ("hnsw", {"ef_search": 32}), ("hnsw", {"ef_search": 64}),
         ("hnsw", {"ef_search": 128}), ("hnsw", {"ef_search": 256}),
         ("lsh", {"bits": 14, "tables": 8}), ("lsh", {"bits": 12, "tables": 16}),
         ("lsh", {"bits": 10, "tables": 16})]


def exp_curves(s):
    """one point per (encoder, index setting): recall@10 on all test queries,
    latency = median single-query encode + median single-query search."""
    rng = np.random.default_rng(0)
    lat_rows = rng.choice(len(s.queries), N_LAT, replace=False)
    out = []
    for enc in ["bow", "rnn", "lstm", "gru", "transformer"]:
        x, encode = s.model(enc, "mean")
        enc_ms, _ = latency_ms(lambda i: encode([s.corpus[s.queries[i]]]), lat_rows)
        qv = x[s.qrows]
        built = {}
        for name, params in SWEEP:
            full = {**s.base["index"].get(name, {}), **params}
            key = name if name != "lsh" else (name, full["bits"], full["tables"])
            if key not in built:  # ivf / hnsw: nprobe and ef_search change without a rebuild
                index = make_index(name, "cosine", full)
                t0 = time.perf_counter(); index.build(x, s.qids); build_s = time.perf_counter() - t0
                built[key] = (index, build_s)
            index, build_s = built[key]
            if name == "faiss_ivf":
                index.index.nprobe = full["nprobe"]
            if name == "hnsw":
                index.ef_search = full["ef_search"]
            t0 = time.perf_counter()
            bulk = Exact(x, s.qids) if name == "brute_force" else index  # same top-k, faster
            recall = s.per_query(bulk.search(qv, K + 1)).mean()
            search_all = time.perf_counter() - t0
            search_ms, search_p95 = latency_ms(lambda i: index.search(qv[i:i + 1], K + 1), lat_rows)
            row = {"encoder": enc, "index": name, "params": params, "recall": round(float(recall), 4),
                   "encode_ms": round(enc_ms, 2), "search_ms": round(search_ms, 3),
                   "search_p95_ms": round(search_p95, 3), "latency_ms": round(enc_ms + search_ms, 2),
                   "scanned": round(float(getattr(index, "scanned", len(x)))),
                   "build_s": round(build_s, 1), "search_all_s": round(search_all, 1)}
            out.append(row)
            print(row, flush=True)
            save("curves", out)  # keep partial results if the run is stopped


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    parser = argparse.ArgumentParser()
    parser.add_argument("experiments", nargs="+", choices=["shuffle", "distances", "swap", "scaling", "curves"])
    parser.add_argument("--quick", action="store_true", help="500 queries, for a smoke test")
    args = parser.parse_args()
    s = Setup(args.quick)
    print(f"{len(s.queries):,} test queries, corpus {len(s.qids):,}", flush=True)
    for name in args.experiments:
        t0 = time.perf_counter()
        print(f"\n== {name}", flush=True)
        globals()[f"exp_{name}"](s)
        print(f"== {name} done in {(time.perf_counter() - t0) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
