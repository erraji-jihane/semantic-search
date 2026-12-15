"""step 5: evaluation, the fixed exam every engine takes.

corpus   = every unique question, all splits (the search space, ~538k)
queries  = questions of one split with >= 1 labelled duplicate
relevant = their direct duplicates only (no transitive a-b-c closure)

run from the repo root: python src/evaluate.py
"""

from collections import defaultdict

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


def main():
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


if __name__ == "__main__":
    main()
