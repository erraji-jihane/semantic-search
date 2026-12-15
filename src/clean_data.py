"""step 3: light cleaning, raw tsv -> data/processed/ (raw file untouched).

only the two fixes decided in step 2: whitespace runs (incl. line breaks)
become one space, and pairs with an empty question are dropped. no
lowercasing or token filtering: that belongs to the swappable tokenizer.

run from the repo root: python src/clean_data.py
"""

import pandas as pd

from paths import CLEAN_TSV, RAW_TSV

QUESTION_COLS = ["question1", "question2"]


def tidy(text):
    """collapse any whitespace run (spaces, tabs, \\n) into one space and trim."""
    return " ".join(text.split())


def main():
    df = pd.read_csv(RAW_TSV, sep="\t", keep_default_na=False)
    n_before = len(df)

    for col in QUESTION_COLS:
        df[col] = df[col].map(tidy)

    empty = (df["question1"] == "") | (df["question2"] == "")
    print(f"Pairs removed (empty question): {empty.sum()}")
    print(df[empty].to_string(), "\n")
    df = df[~empty]

    # sanity checks: fail loudly if a fix did not apply
    for col in QUESTION_COLS:
        assert (df[col] != "").all(), f"empty text left in {col}"
        assert not df[col].str.contains("\n").any(), f"line break left in {col}"

    CLEAN_TSV.parent.mkdir(parents=True, exist_ok=True)
    # lineterminator="\n": byte-identical output on windows, linux and colab
    df.to_csv(CLEAN_TSV, sep="\t", index=False, lineterminator="\n")
    # round trip: re-read to catch quoting / write errors
    n_saved = len(pd.read_csv(CLEAN_TSV, sep="\t", keep_default_na=False))
    assert n_saved == len(df), "saved file has a different number of pairs"

    print(f"Pairs before: {n_before:,}")
    print(f"Pairs after:  {len(df):,}")
    print(f"Saved to {CLEAN_TSV} (read back: {n_saved:,} pairs, OK)")


if __name__ == "__main__":
    main()
