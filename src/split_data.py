"""step 4: leakage-free train / val / test split, by question component.

components of the question graph (edges = all pairs, option a from 4b) are
assigned whole to one split, so no question and no pair spans two splits.
components above BIG_GROUP questions go to train, so one topic cannot
dominate val / test. the rest are shuffled with data.split_seed and filled
80 / 10 / 10 by question count.

run from the repo root: python src/split_data.py
"""

import numpy as np
import pandas as pd
import yaml

from paths import CLEAN_TSV, CONFIG, SPLIT_TSV

FRACTIONS = {"train": 0.8, "val": 0.1, "test": 0.1}
BIG_GROUP = 500  # questions; larger components always go to train


def find_groups(qids, links):
    """connected components via union-find; returns qid -> root id."""
    parent = {q: q for q in qids}  # every qid starts as its own root

    def find(q):
        # walk up to the root; path halving keeps the trees shallow
        while parent[q] != q:
            parent[q] = parent[parent[q]]
            q = parent[q]
        return q

    for a, b in links:
        root_a, root_b = find(a), find(b)
        if root_a != root_b:
            parent[root_a] = root_b  # union: attach a's tree under b's root

    return {q: find(q) for q in qids}


def assign_splits(group, seed):
    """assign whole components to splits; returns (qid -> split, n big components)."""
    roots = pd.Series(group)  # qid -> root
    sizes = roots.value_counts().sort_index()  # root -> size, sorted so the shuffle is reproducible
    big = sizes[sizes > BIG_GROUP]
    rest = sizes[sizes <= BIG_GROUP]
    rest = rest.iloc[np.random.default_rng(seed).permutation(len(rest))]

    # fraction of all questions already placed before each component is added;
    # big components count as placed first (in train)
    start = (big.sum() + rest.cumsum() - rest) / sizes.sum()
    train_end = FRACTIONS["train"]
    val_end = train_end + FRACTIONS["val"]
    names = np.select([start < train_end, start < val_end], ["train", "val"], default="test")

    split_of_root = dict(zip(rest.index, names)) | {root: "train" for root in big.index}
    return roots.map(split_of_root), len(big)


def main():
    with open(CONFIG) as f:
        seed = yaml.safe_load(f)["data"]["split_seed"]

    df = pd.read_csv(CLEAN_TSV, sep="\t", keep_default_na=False)
    qids = pd.concat([df["qid1"], df["qid2"]]).unique()
    group = find_groups(qids, zip(df["qid1"], df["qid2"]))
    split, n_big = assign_splits(group, seed)

    # a pair inherits its questions' split (both are in the same component)
    df["split"] = df["qid1"].map(split)
    assert (df["qid2"].map(split) == df["split"]).all(), "a pair spans two splits"

    # leakage check from the pair side: no qid may appear in two splits
    qids_in = {s: set(df.loc[df["split"] == s, ["qid1", "qid2"]].to_numpy().ravel())
               for s in FRACTIONS}
    for a, b in [("train", "val"), ("train", "test"), ("val", "test")]:
        assert not qids_in[a] & qids_in[b], f"question in both {a} and {b}"

    print(f"split_seed: {seed}   components > {BIG_GROUP} questions -> train: {n_big}\n")
    print(f"{'split':<6} {'questions':>10} {'share':>6} {'pairs':>8} {'dup pairs':>10} "
          f"{'dup rate':>8} {'questions with a dup':>20}")
    for s in FRACTIONS:
        part = df[df["split"] == s]
        dups = part[part["is_duplicate"] == 1]
        n_q = (split == s).sum()
        n_with_dup = pd.concat([dups["qid1"], dups["qid2"]]).nunique()  # possible search queries
        print(f"{s:<6} {n_q:>10,} {n_q / len(split):>6.1%} {len(part):>8,} {len(dups):>10,} "
              f"{len(dups) / len(part):>8.1%} {n_with_dup:>20,}")
    print("\nleakage check: no question in two splits, OK")

    df.to_csv(SPLIT_TSV, sep="\t", index=False, lineterminator="\n")
    print(f"Saved to {SPLIT_TSV} ({len(df):,} pairs)")


if __name__ == "__main__":
    main()
