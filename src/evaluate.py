"""step 5: evaluation, the fixed exam every engine takes.

corpus   = every unique question, all splits (the search space, ~538k)
queries  = questions of one split with >= 1 labelled duplicate
relevant = their direct duplicates only (no transitive a-b-c closure)

run from the repo root: python src/evaluate.py
"""

from collections import defaultdict

import numpy as np
import pandas as pd

from paths import SPLIT_TSV


def load_eval_set(split="test"):
    """returns (corpus, queries, relevant) for one split.

    corpus:   qid -> question text, every unique question
    queries:  sorted qids of `split` that have at least one duplicate
    relevant: qid -> set of qids labelled duplicate of it
    """
    df = pd.read_csv(SPLIT_TSV, sep="\t", keep_default_na=False)

    side1 = df[["qid1", "question1"]].set_axis(["qid", "question"], axis=1)
    side2 = df[["qid2", "question2"]].set_axis(["qid", "question"], axis=1)
    corpus = pd.concat([side1, side2]).drop_duplicates("qid").set_index("qid")["question"].to_dict()

    # answer key: duplicate is symmetric, so each pair adds both directions
    dups = df[(df["split"] == split) & (df["is_duplicate"] == 1)]
    relevant = defaultdict(set)
    for a, b in zip(dups["qid1"], dups["qid2"]):
        if a != b:  # a query never counts as its own answer
            relevant[a].add(b)
            relevant[b].add(a)

    queries = sorted(relevant)  # sorted: same order on every run
    return corpus, queries, dict(relevant)


def recall_at_k(results, relevant, k=10):
    """mean recall@k over the queries in `relevant`.

    results:  qid -> ranked list of retrieved qids, best first
    relevant: qid -> set of correct qids
    per query: |top k ∩ correct| / min(|correct|, k); the min() caps the
    denominator so a perfect engine scores 1.0 even with > k duplicates.
    the query itself is dropped from its results before cutting to k.
    """
    scores = []
    for q, correct in relevant.items():
        top = [r for r in results.get(q, []) if r != q][:k]  # missing query -> empty -> 0
        scores.append(len(set(top) & correct) / min(len(correct), k))
    return sum(scores) / len(scores)


def main():
    # hand check of recall_at_k, k = 2:
    #   query 1: answers {2, 3}, results [1, 2, 9] -> drop self -> [2, 9] -> 1/2 = 0.5
    #   query 4: answers {5},    results [8, 5]    -> 1/1 = 1.0
    #   query 6: answers {7, 8, 9}, results [7, 8] -> 2/min(3, 2) = 1.0 (cap)
    #   mean = (0.5 + 1.0 + 1.0) / 3 = 0.833
    toy = recall_at_k({1: [1, 2, 9], 4: [8, 5], 6: [7, 8]},
                      {1: {2, 3}, 4: {5}, 6: {7, 8, 9}}, k=2)
    assert abs(toy - 2.5 / 3) < 1e-9, toy
    print(f"hand check recall@2: {toy:.3f} (expected 0.833), OK\n")

    corpus, queries, relevant = load_eval_set("test")
    n_rel = pd.Series([len(relevant[q]) for q in queries])

    print(f"corpus (all questions): {len(corpus):,}")
    print(f"test queries:           {len(queries):,}")
    print(f"duplicates per query:   mean {n_rel.mean():.2f}, max {n_rel.max()}, "
          f"exactly 1: {(n_rel == 1).mean():.1%}\n")

    q = queries[0]
    print(f"example query {q}: {corpus[q]}")
    for r in sorted(relevant[q]):
        print(f"  correct answer {r}: {corpus[r]}")

    # ruler check on the real exam: two fake engines with known scores
    rng = np.random.default_rng(0)
    picks = rng.choice(np.array(list(corpus)), size=(len(queries), 11))  # 11: room to drop self
    random_results = {q: row.tolist() for q, row in zip(queries, picks)}
    cheater_results = {q: sorted(relevant[q]) for q in queries}  # reads the answer key

    r_random = recall_at_k(random_results, relevant)
    r_cheater = recall_at_k(cheater_results, relevant)
    assert r_cheater == 1.0, r_cheater
    print(f"\nrandom  engine recall@10: {r_random:.4%}  (expected ~0%)")
    print(f"cheater engine recall@10: {r_cheater:.4%}  (expected 100%), OK")


if __name__ == "__main__":
    main()
