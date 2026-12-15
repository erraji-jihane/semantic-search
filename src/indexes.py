"""step 9: indexes, store the corpus vectors and return the top-k qids for each query.

brute_force: exact; scores every query against every corpus vector. slow
but never misses a match: the reference the approximate indexes
(lsh, faiss_ivf, hnsw) are measured against.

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


INDEXES = {"brute_force": BruteForce}  # lsh | faiss_ivf | hnsw come later


def make_index(name, distance):
    if name not in INDEXES:
        raise NotImplementedError(f"index {name!r} not built yet; available: {list(INDEXES)}")
    return INDEXES[name](distance)


def main():
    # hand check: 4 corpus points, query [1, 0], cosine
    #   qid 10 [1, 0] -> 1.0   qid 11 [0, 1] -> 0.0   qid 12 [1, 1] -> 0.707   qid 13 [-1, 0] -> -1.0
    index = make_index("brute_force", "cosine")
    index.build(np.array([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0], [-1.0, 0.0]]), [10, 11, 12, 13])
    top = index.search(np.array([[1.0, 0.0], [0.0, 2.0]]), k=2)
    assert top.tolist() == [[10, 12], [11, 12]], top  # 2nd query [0, 2]: same direction as qid 11
    print(f"top-2 for [1, 0] and [0, 2]: {top.tolist()}")
    print("hand check: OK")


if __name__ == "__main__":
    main()
