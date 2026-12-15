"""Step 4: split the questions into train / val / test without leakage.

Part 4b (this version): MEASURE ONLY. Build groups of linked questions
two ways and print their sizes, so we can choose option A or B.
Reads data/processed/quora_pairs_clean.tsv, saves nothing.

Run from the repo root:
    python src/split_data.py
"""

import pandas as pd

CLEAN = "data/processed/quora_pairs_clean.tsv"


def find_groups(qids, links):
    """Put linked questions in the same group ("union-find").

    Every question starts as its own group. For each link (a, b) we merge
    the group of a with the group of b. Example:
        links A-B, A-C, D-E  ->  groups {A, B, C}, {D, E}

    Returns a dict: qid -> group id (the id of one member of the group).
    """
    parent = {q: q for q in qids}  # each question points to itself = own group

    def find(q):
        # Follow the pointers up to the group's "boss" (points to itself).
        while parent[q] != q:
            parent[q] = parent[parent[q]]  # shortcut: makes later finds faster
            q = parent[q]
        return q

    for a, b in links:
        boss_a, boss_b = find(a), find(b)
        if boss_a != boss_b:
            parent[boss_a] = boss_b  # merge: a's group joins b's group

    return {q: find(q) for q in qids}


def main():
    df = pd.read_csv(CLEAN, sep="\t", keep_default_na=False)
    qids = pd.concat([df["qid1"], df["qid2"]]).unique()
    print(f"Pairs: {len(df):,}   Unique questions: {len(qids):,}\n")

    dups = df[df["is_duplicate"] == 1]
    options = {
        "A: linked by ALL pairs": df,
        "B: linked by DUPLICATE pairs only": dups,
    }
    for name, links in options.items():
        group = find_groups(qids, zip(links["qid1"], links["qid2"]))
        sizes = pd.Series(group).value_counts()  # group id -> number of questions

        # Pairs whose two questions are in different groups: in option B
        # these could land in different splits and would have to be dropped.
        crossing = (df["qid1"].map(group) != df["qid2"].map(group)).sum()

        print(name)
        print(f"  groups:                {len(sizes):,}")
        print(f"  biggest group:         {sizes.iloc[0]:,} questions "
              f"({sizes.iloc[0] / len(qids):.1%} of all)")
        print(f"  groups of 1 question:  {(sizes == 1).sum():,}")
        print(f"  pairs across groups:   {crossing:,} of {len(df):,}\n")


if __name__ == "__main__":
    main()
