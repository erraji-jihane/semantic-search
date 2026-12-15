"""step 9: distances as similarity scores (higher = closer), so every index ranks the same way.

cosine:    angle only; corpus normalised once, then a dot product
dot:       raw q . x; also rewards long vectors
euclidean: -||q - x||^2 = 2 q.x - ||x||^2 - ||q||^2, expanded so it is one
           matrix product instead of 538k vector subtractions

run from the repo root: python src/distances.py   (hand check)
"""

import numpy as np

NAMES = ("cosine", "dot", "euclidean")


def normalize(x):
    """rows scaled to length 1 (zero rows stay zero)."""
    return x / np.maximum(np.linalg.norm(x, axis=1, keepdims=True), 1e-12)


def prepare(corpus, name):
    """per-corpus work done once at index build time -> (matrix, extra)."""
    if name not in NAMES:
        raise ValueError(f"distance must be one of {NAMES}, got {name!r}")
    if name == "cosine":
        return normalize(corpus), None
    if name == "euclidean":
        return corpus, (corpus ** 2).sum(axis=1)  # ||x||^2 per corpus row
    return corpus, None


def scores(queries, prepared, name):
    """[nq, dim] queries vs prepared corpus -> [nq, n] similarity, higher = closer."""
    matrix, extra = prepared
    if name == "cosine":
        return normalize(queries) @ matrix.T
    if name == "dot":
        return queries @ matrix.T
    q_sq = (queries ** 2).sum(axis=1)[:, None]
    return 2 * queries @ matrix.T - extra[None, :] - q_sq


def main():
    # hand check: q = [1, 0] vs x1 = [2, 0], x2 = [0, 1], x3 = [3, 3]
    q = np.array([[1.0, 0.0]])
    x = np.array([[2.0, 0.0], [0.0, 1.0], [3.0, 3.0]])
    expected = {
        "cosine": [1.0, 0.0, 3 / np.sqrt(18)],  # 3 / (1 * 4.243) = 0.707
        "dot": [2.0, 0.0, 3.0],  # x3 wins: long vector
        "euclidean": [-1.0, -2.0, -13.0],  # -(1^2 + 0^2), -(1^2 + 1^2), -(2^2 + 3^2)
    }
    for name, want in expected.items():
        got = scores(q, prepare(x, name), name)[0]
        assert np.allclose(got, want), (name, got)
        ranking = " > ".join(f"x{i + 1}" for i in np.argsort(-got))
        print(f"{name:<9} scores {np.round(got, 3)}   ranking {ranking}")
    print("hand check: OK")


if __name__ == "__main__":
    main()
