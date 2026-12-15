"""step 8: sentence encoders, text -> one vector per question.

bow (bag of words) = mean of the glove vectors of the real tokens. no
training: the baseline every trained encoder must beat. word order is
ignored ("dog bites man" == "man bites dog").

run from the repo root: python src/encoders.py
"""

import time

import numpy as np
import yaml

from embeddings import cosine, load_embeddings
from evaluate import load_eval_set
from paths import CONFIG
from tokenizer import PAD, UNK, encode

BATCH = 4096  # questions per batch: 4096 x 40 x 300 float32 ~ 200 MB


def encode_texts(texts, vocab, cfg):
    """texts -> (ids [n, max_len] int32, real lengths [n] int32)."""
    ids = np.zeros((len(texts), cfg["max_len"]), dtype=np.int32)
    lengths = np.zeros(len(texts), dtype=np.int32)
    for i, text in enumerate(texts):
        ids[i], lengths[i] = encode(text, vocab, cfg["max_len"], cfg["lowercase"], cfg["truncate"])
    return ids, lengths


def bow(ids, lengths, table):
    """mean of the word vectors of the real tokens -> [n, dim] float32.

    <pad> rows are zero, so summing all max_len rows and dividing by the
    real length averages the real tokens only. batched: all 538k at once
    would be a 538k x 40 x 300 array (~26 GB).
    """
    out = np.empty((len(ids), table.shape[1]), dtype=np.float32)
    for start in range(0, len(ids), BATCH):
        end = start + BATCH
        summed = table[ids[start:end]].sum(axis=1)  # [b, max_len, dim] -> [b, dim]
        out[start:end] = summed / np.maximum(lengths[start:end], 1)[:, None]  # max(.., 1): no / 0
    return out


def main():
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)["tokenizer"]

    # hand check, 2-d vectors: q1 = ids [2, 3] + pad, q2 = id [4] + 2 pads
    toy_table = np.array([[0, 0], [9, 9], [1, 0], [0, 1], [1, 1]], dtype=np.float32)
    toy = bow(np.array([[2, 3, 0], [4, 0, 0]]), np.array([2, 1]), toy_table)
    assert np.allclose(toy, [[0.5, 0.5], [1.0, 1.0]]), toy  # pads not counted in the mean
    print("hand check: OK\n")

    vocab, table = load_embeddings(cfg)
    assert vocab[PAD] == 0 and vocab[UNK] == 1

    corpus, queries, relevant = load_eval_set("test")
    qids = list(corpus)
    t0 = time.perf_counter()
    ids, lengths = encode_texts([corpus[q] for q in qids], vocab, cfg)
    t1 = time.perf_counter()
    vecs = bow(ids, lengths, table)
    t2 = time.perf_counter()
    print(f"corpus vectors: {vecs.shape[0]:,} x {vecs.shape[1]}   "
          f"(text -> ids {t1 - t0:.1f} s, ids -> vectors {t2 - t1:.1f} s)")

    # sanity: a query should be closer to its duplicate than to a random question
    row = {q: i for i, q in enumerate(qids)}
    rng = np.random.default_rng(0)
    sample = queries[:1000]
    dup = np.mean([cosine(vecs[row[q]], vecs[row[min(relevant[q])]]) for q in sample])
    rnd = np.mean([cosine(vecs[row[q]], vecs[rng.integers(len(qids))]) for q in sample])
    print(f"mean cosine over {len(sample):,} test queries: "
          f"with its duplicate {dup:.2f}, with a random question {rnd:.2f}")


if __name__ == "__main__":
    main()
