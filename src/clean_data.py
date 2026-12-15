"""Step 3: light cleaning of the Quora pairs.

Reads  data/raw/quora_duplicate_questions.tsv   (never changed)
Writes data/processed/quora_pairs_clean.tsv

Only two fixes, both decided in Step 2:
  1. line breaks inside a question become spaces
  2. pairs with an empty question are removed
No lowercasing, no removing words or punctuation, no cutting long
questions: those are later, swappable choices (tokenizer / encoder).

Run from the repo root:
    python src/clean_data.py
"""

from pathlib import Path

import pandas as pd

RAW = Path("data/raw/quora_duplicate_questions.tsv")
OUT = Path("data/processed/quora_pairs_clean.tsv")


def tidy(text):
    """Turn any run of spaces / tabs / line breaks into one space, trim the ends.

    "  How do I\\nlearn?  "  ->  "How do I learn?"
    """
    return " ".join(text.split())


def main():
    df = pd.read_csv(RAW, sep="\t", keep_default_na=False)
    n_before = len(df)

    # --- Fix 1: line breaks -> spaces (in both question columns) ------
    for col in ["question1", "question2"]:
        df[col] = df[col].map(tidy)

    # --- Fix 2: remove pairs where either question is empty ----------
    empty = (df["question1"] == "") | (df["question2"] == "")
    print(f"Pairs removed (empty question): {empty.sum()}")
    print(df[empty].to_string(), "\n")
    df = df[~empty]  # ~ means "not": keep the pairs that are NOT empty

    # --- Check that the fixes worked (stops with an error if not) ----
    for col in ["question1", "question2"]:
        assert (df[col] != "").all(), f"empty text left in {col}"
        assert not df[col].str.contains("\n").any(), f"line break left in {col}"

    # --- Save, then read it back to check nothing was lost -----------
    OUT.parent.mkdir(parents=True, exist_ok=True)  # create data/processed/
    # lineterminator="\n": same bytes on Windows, Linux and Colab
    df.to_csv(OUT, sep="\t", index=False, lineterminator="\n")
    n_saved = len(pd.read_csv(OUT, sep="\t", keep_default_na=False))
    assert n_saved == len(df), "saved file has a different number of pairs"

    print(f"Pairs before: {n_before:,}")
    print(f"Pairs after:  {len(df):,}")
    print(f"Saved to {OUT} (read back: {n_saved:,} pairs, OK)")


if __name__ == "__main__":
    main()
