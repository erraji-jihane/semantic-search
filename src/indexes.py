"""step 9: indexes, store the corpus vectors and return the top-k qids for each query.

brute_force: exact; scores every query against every corpus vector. slow
but never misses a match: the reference the approximate indexes
(lsh, faiss_ivf, hnsw) are measured against.

lsh: random hyperplanes; rows with the same sign pattern share a bucket,
only bucket mates of the query are scored. own numpy code.

run from the repo root: python src/indexes.py   (hand check)
"""

import numpy as np

from distances import prepare, scores

BATCH = 128  # queries per batch: 128 x 538k float32 scores ~ 275 MB


class BruteForce:
    def __init__(self, distance):
        self.distance = distance

    def build(self, vectors, qids):
        """store the corpus once; row i of `vectors` belongs to qids[i]."""
        self.prepared = prepare(vectors, self.distance)
        self.qids = np.asarray(qids)

    def search(self, queries, k):
        """[nq, dim] -> [nq, k] qids, best first."""
        out = np.empty((len(queries), k), dtype=self.qids.dtype)
        for start in range(0, len(queries), BATCH):
            s = scores(queries[start:start + BATCH], self.prepared, self.distance)  # [b, n]
            # argpartition: the k best in any order, O(n); then sort only those k
            top = np.argpartition(-s, k - 1, axis=1)[:, :k]
            order = np.argsort(-np.take_along_axis(s, top, axis=1), axis=1)
            out[start:start + BATCH] = self.qids[np.take_along_axis(top, order, axis=1)]
        return out


class LSH:
    """random-hyperplane lsh: `tables` hash tables, each code = signs vs `bits` random planes.
    candidates = every corpus row sharing the query's code in at least one table,
    then reranked with the exact distance."""

    def __init__(self, distance, bits=16, tables=8, seed=0):
        self.distance, self.bits, self.tables, self.seed = distance, bits, tables, seed

    @staticmethod
    def codes(x, planes):
        """[n, dim] x [dim, bits] -> one int per row: bit j = 1 if row is on the + side of plane j."""
        return ((x @ planes) > 0).astype(np.int64) @ (1 << np.arange(planes.shape[1], dtype=np.int64))

    def build(self, vectors, qids, planes=None):
        """planes: [tables, dim, bits]; random gaussian unless given (hand check)."""
        self.prepared = prepare(vectors, self.distance)
        self.qids = np.asarray(qids)
        if planes is None:
            rng = np.random.default_rng(self.seed)
            planes = rng.standard_normal((self.tables, vectors.shape[1], self.bits)).astype(vectors.dtype)
        self.planes = planes
        self.buckets = []  # per table: (sorted codes, row ids in that order); a bucket = one run of equal codes
        for p in planes:
            c = self.codes(vectors, p)
            order = np.argsort(c, kind="stable")
            self.buckets.append((c[order], order))

    def search(self, queries, k):
        """[nq, dim] -> [nq, k] qids, best first; -1 pads when fewer than k candidates."""
        out = np.full((len(queries), k), -1, dtype=self.qids.dtype)
        qcodes = np.stack([self.codes(queries, p) for p in self.planes])  # [tables, nq]
        matrix, extra = self.prepared
        scanned = 0
        for i in range(len(queries)):
            parts = [order[np.searchsorted(c, code, "left"):np.searchsorted(c, code, "right")]
                     for (c, order), code in zip(self.buckets, qcodes[:, i])]
            cand = np.unique(np.concatenate(parts))
            scanned += len(cand)
            if len(cand) == 0:
                continue
            sub = (matrix[cand], None if extra is None else extra[cand])
            s = scores(queries[i:i + 1], sub, self.distance)[0]
            top = cand[np.argsort(-s)[:k]]
            out[i, :len(top)] = self.qids[top]
        self.scanned = scanned / max(len(queries), 1)  # mean candidates per query
        return out


INDEXES = {"brute_force": BruteForce, "lsh": LSH}  # faiss_ivf | hnsw come later


def make_index(name, distance, params=None):
    """params: the index's own block from the config, e.g. {bits: 16, tables: 8} for lsh."""
    if name not in INDEXES:
        raise NotImplementedError(f"index {name!r} not built yet; available: {list(INDEXES)}")
    return INDEXES[name](distance, **(params or {}))


def main():
    # hand check: 4 corpus points, query [1, 0], cosine
    #   qid 10 [1, 0] -> 1.0   qid 11 [0, 1] -> 0.0   qid 12 [1, 1] -> 0.707   qid 13 [-1, 0] -> -1.0
    index = make_index("brute_force", "cosine")
    index.build(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]), [10, 11, 12, 13])
    top = index.search(np.array([[1.0, 0.0], [0.0, 2.0]]), k=2)
    assert top.tolist() == [[10, 12], [11, 12]], top  # 2nd query [0, 2]: same direction as qid 11
    print(f"top-2 for [1, 0] and [0, 2]: {top.tolist()}")
    print("hand check brute force: OK")

    # hand check lsh: 1 table, 2 planes = the two axes, so code = (x > 0) + 2 * (y > 0)
    #   qid 20 [1, 1] -> 3   qid 21 [2, 1] -> 3   qid 22 [-1, 1] -> 2   qid 23 [-1, -1] -> 0
    #   query [1, 2] -> 3: candidates only 20 and 21; cos 0.949 vs 0.800; 22 never scored
    lsh = make_index("lsh", "cosine", {"bits": 2, "tables": 1})
    lsh.build(np.array([[1.0, 1.0], [2.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]), [20, 21, 22, 23],
              planes=np.eye(2)[None])
    top = lsh.search(np.array([[1.0, 2.0]]), k=3)
    assert top.tolist() == [[20, 21, -1]], top
    print(f"lsh top-3 for [1, 2]: {top.tolist()} (only its bucket is searched)")

    # sanity: lsh vs exact on random clustered data -> share of the true top-10 found
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((50, 32))
    x = (centers[rng.integers(0, 50, 20000)] + 0.5 * rng.standard_normal((20000, 32))).astype(np.float32)
    q = x[:200] + 0.1 * rng.standard_normal((200, 32)).astype(np.float32)
    exact = make_index("brute_force", "cosine")
    exact.build(x, np.arange(len(x)))
    truth = exact.search(q, 10)
    for bits, tables in [(8, 4), (12, 8), (16, 8)]:
        lsh = make_index("lsh", "cosine", {"bits": bits, "tables": tables})
        lsh.build(x, np.arange(len(x)))
        got = lsh.search(q, 10)
        found = np.mean([len(set(g) & set(t)) / 10 for g, t in zip(got, truth)])
        print(f"lsh bits {bits:>2} tables {tables}: finds {found:.0%} of exact top-10, "
              f"scans {lsh.scanned:,.0f} of {len(x):,} rows")
    print("hand check lsh: OK")


if __name__ == "__main__":
    main()
