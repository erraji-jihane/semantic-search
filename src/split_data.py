"""step 4: leakage-free train / val / test split, by question component.

part 4b (this version): measure only. builds the connected components of
the question graph two ways and prints their sizes, to choose between
  a: edges = all pairs        (no pair can cross components)
  b: edges = duplicates only  (crossing pairs would have to be dropped)
reads the clean tsv, saves nothing.

run from the repo root: python src/split_data.py
"""

import pandas as pd

from paths import CLEAN_TSV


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


def main():
    df = pd.read_csv(CLEAN_TSV, sep="\t", keep_default_na=False)
    qids = pd.concat([df["qid1"], df["qid2"]]).unique()
    print(f"Pairs: {len(df):,}   Unique questions: {len(qids):,}\n")

    options = {
        "A: linked by ALL pairs": df,
        "B: linked by DUPLICATE pairs only": df[df["is_duplicate"] == 1],
    }
    for name, links in options.items():
        group = find_groups(qids, zip(links["qid1"], links["qid2"]))
        sizes = pd.Series(group).value_counts()  # component sizes, largest first
        biggest = sizes.iloc[0]
        # pairs whose two questions sit in different components
        # (always 0 for a; for b these pairs could not be kept)
        crossing = (df["qid1"].map(group) != df["qid2"].map(group)).sum()

        print(name)
        print(f"  groups:                {len(sizes):,}")
        print(f"  biggest group:         {biggest:,} questions ({biggest / len(qids):.1%} of all)")
        print(f"  groups of 1 question:  {(sizes == 1).sum():,}")
        print(f"  pairs across groups:   {crossing:,} of {len(df):,}\n")


if __name__ == "__main__":
    main()
