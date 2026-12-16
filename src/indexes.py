"""step 9: indexes, store the corpus vectors and return the top-k qids for each query.

brute_force: exact; scores every query against every corpus vector. slow
but never misses a match: the reference the approximate indexes
(lsh, faiss_ivf, hnsw) are measured against.

lsh: random hyperplanes; rows with the same sign pattern share a bucket,
only bucket mates of the query are scored. own numpy code.

faiss_ivf: inverted file; k-means cells, a query scores only its nprobe
nearest cells. faiss library (IndexIVFFlat).

hnsw: graph of near neighbours in layers; greedy walk from the top layer
down. faiss library (IndexHNSWFlat).

run from the repo root: python src/indexes.py   (hand check)
"""

import numpy as np

from distances import normalize, prepare, scores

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
    then reranked with the exact distance. center: planes go through the corpus
    mean, not the origin (word averages all point roughly the same way, so planes
    through the origin put almost every row on the same side)."""

    def __init__(self, distance, bits=16, tables=8, seed=0, center=True):
        self.distance, self.bits, self.tables, self.seed, self.center = distance, bits, tables, seed, center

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
        self.mean = vectors.mean(axis=0) if self.center else np.zeros(vectors.shape[1], vectors.dtype)
        self.buckets = []  # per table: (sorted codes, row ids in that order); a bucket = one run of equal codes
        for p in planes:
            c = self.codes(vectors - self.mean, p)
            order = np.argsort(c, kind="stable")
            self.buckets.append((c[order], order))

    def search(self, queries, k):
        """[nq, dim] -> [nq, k] qids, best first; -1 pads when fewer than k candidates."""
        out = np.full((len(queries), k), -1, dtype=self.qids.dtype)
        qcodes = np.stack([self.codes(queries - self.mean, p) for p in self.planes])  # [tables, nq]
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


class _Faiss:
    """shared faiss plumbing: cosine = inner product on unit vectors, dot = inner product,
    euclidean = l2. faiss row ids are mapped back to qids."""

    def __init__(self, distance):
        import faiss  # imported here so brute_force / lsh runs never need it
        self.faiss, self.distance = faiss, distance
        self.metric = faiss.METRIC_L2 if distance == "euclidean" else faiss.METRIC_INNER_PRODUCT

    def prep(self, x):
        x = np.ascontiguousarray(x, dtype=np.float32)
        return normalize(x) if self.distance == "cosine" else x

    def flat(self, dim):
        """exact faiss index with the right metric (ivf's centroid finder)."""
        return self.faiss.IndexFlatL2(dim) if self.distance == "euclidean" else self.faiss.IndexFlatIP(dim)

    def to_qids(self, ids):
        """faiss ids -> qids; -1 (not enough candidates) stays -1."""
        return np.where(ids >= 0, self.qids[np.maximum(ids, 0)], -1)


class FaissIVF(_Faiss):
    """inverted file: k-means splits the corpus into `nlist` cells; a query
    only scores the rows of its `nprobe` nearest cells."""

    def __init__(self, distance, nlist=1024, nprobe=16, seed=0):
        super().__init__(distance)
        self.nlist, self.nprobe, self.seed = nlist, nprobe, seed

    def build(self, vectors, qids, centroids=None):
        """centroids: [nlist, dim] fixed cell centres instead of k-means (hand check)."""
        x = self.prep(vectors)
        self.qids = np.asarray(qids)
        self.quantizer = self.flat(x.shape[1])
        self.index = self.faiss.IndexIVFFlat(self.quantizer, x.shape[1], self.nlist, self.metric)
        if centroids is None:
            self.index.cp.seed = self.seed
            self.index.train(x)  # k-means on (a sample of) the corpus
        else:
            self.quantizer.add(self.prep(centroids))
            self.index.is_trained = True
        self.index.add(x)  # each row goes into the list of its nearest centroid
        self.index.nprobe = self.nprobe

    def search(self, queries, k):
        stats = self.faiss.cvar.indexIVF_stats
        stats.reset()
        _, ids = self.index.search(self.prep(queries), k)
        self.scanned = stats.ndis / max(len(queries), 1)
        return self.to_qids(ids)


class FaissHNSW(_Faiss):
    """hierarchical navigable small world graph: every row is linked to ~m close rows;
    search walks the graph greedily from the top (sparse) layer down, keeping the
    ef_search best rows seen so far."""

    def __init__(self, distance, m=32, ef_construction=100, ef_search=64):
        super().__init__(distance)
        self.m, self.ef_construction, self.ef_search = m, ef_construction, ef_search

    def build(self, vectors, qids):
        x = self.prep(vectors)
        self.qids = np.asarray(qids)
        self.index = self.faiss.IndexHNSWFlat(x.shape[1], self.m, self.metric)
        self.index.hnsw.efConstruction = self.ef_construction  # candidates kept while linking a new row
        self.index.add(x)  # no training: rows are inserted one by one into the graph
        self.index.hnsw.efSearch = self.ef_search

    def search(self, queries, k):
        stats = self.faiss.cvar.hnsw_stats
        stats.reset()
        self.index.hnsw.efSearch = max(self.ef_search, k)  # the result list must hold k rows
        _, ids = self.index.search(self.prep(queries), k)
        self.scanned = stats.ndis / max(len(queries), 1)
        return self.to_qids(ids)


INDEXES = {"brute_force": BruteForce, "lsh": LSH, "faiss_ivf": FaissIVF, "hnsw": FaissHNSW}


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
    lsh = make_index("lsh", "cosine", {"bits": 2, "tables": 1, "center": False})
    lsh.build(np.array([[1.0, 1.0], [2.0, 1.0], [-1.0, 1.0], [-1.0, -1.0]]), [20, 21, 22, 23],
              planes=np.eye(2)[None])
    top = lsh.search(np.array([[1.0, 2.0]]), k=3)
    assert top.tolist() == [[20, 21, -1]], top
    print(f"lsh top-3 for [1, 2]: {top.tolist()} (only its bucket is searched)")
    print("hand check lsh: OK")

    # hand check ivf: 2 fixed cells, centres [1, 0] and [0, 1], nprobe 1, cosine
    #   qid 30 [10, 0] and 31 [9, 1] -> cell [1, 0];  32 [0, 10] and 33 [1, 9] -> cell [0, 1]
    #   query [5, 4] (unit [0.781, 0.625]) is closer to centre [1, 0] (0.781 vs 0.625): only cell 1 is scored
    #   cos: 31 0.845, 30 0.781; 33 (0.707) would be 3rd in brute force but sits in the other cell
    ivf = make_index("faiss_ivf", "cosine", {"nlist": 2, "nprobe": 1})
    ivf.build(np.array([[10.0, 0.0], [9.0, 1.0], [0.0, 10.0], [1.0, 9.0]]), [30, 31, 32, 33],
              centroids=np.eye(2))
    top = ivf.search(np.array([[5.0, 4.0]]), k=3)
    assert top.tolist() == [[31, 30, -1]], top
    print(f"ivf top-3 for [5, 4]: {top.tolist()} (only the nearest cell is searched)")
    print("hand check ivf: OK")

    # hand check hnsw: on 4 rows the graph links everything, so it must equal brute force
    hnsw = make_index("hnsw", "cosine", {"m": 4})
    hnsw.build(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]), [10, 11, 12, 13])
    top = hnsw.search(np.array([[1.0, 0.0], [0.0, 2.0]]), k=2)
    assert top.tolist() == [[10, 12], [11, 12]], top
    print(f"hnsw top-2 for [1, 0] and [0, 2]: {top.tolist()} (same as brute force)")
    print("hand check hnsw: OK\n")

    # sanity: approximate vs exact on random clustered data -> share of the true top-10 found
    rng = np.random.default_rng(0)
    centers = rng.standard_normal((50, 32))
    x = (centers[rng.integers(0, 50, 20000)] + 0.5 * rng.standard_normal((20000, 32))).astype(np.float32)
    q = x[:200] + 0.1 * rng.standard_normal((200, 32)).astype(np.float32)
    exact = make_index("brute_force", "cosine")
    exact.build(x, np.arange(len(x)))
    truth = exact.search(q, 10)
    for name, params in [("lsh", {"bits": 8, "tables": 4}), ("lsh", {"bits": 12, "tables": 8}),
                         ("lsh", {"bits": 16, "tables": 8}),
                         ("faiss_ivf", {"nlist": 128, "nprobe": 1}), ("faiss_ivf", {"nlist": 128, "nprobe": 8}),
                         ("hnsw", {"m": 8, "ef_search": 10}), ("hnsw", {"m": 32, "ef_search": 64})]:
        index = make_index(name, "cosine", params)
        index.build(x, np.arange(len(x)))
        got = index.search(q, 10)
        found = np.mean([len(set(g) & set(t)) / 10 for g, t in zip(got, truth)])
        print(f"{name:<9} {str(params):<28} finds {found:4.0%} of exact top-10, "
              f"scores {index.scanned:6,.0f} of {len(x):,} rows")


if __name__ == "__main__":
    main()
