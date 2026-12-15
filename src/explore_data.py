"""Step 2: look inside the Quora file and print basic facts.

Only reads and counts. Changes nothing, saves nothing.

Run from the repo root:
    python src/explore_data.py
"""

import re

import pandas as pd

PATH = "data/raw/quora_duplicate_questions.tsv"


def count_tokens(text):
    """Rough word count, for this step only (the real tokenizer comes later).

    Lowercase, then cut into words and punctuation marks:
    "What's AI?" -> ["what", "'", "s", "ai", "?"] -> 5 tokens
    """
    return len(re.findall(r"\w+|[^\w\s]", text.lower()))


def main():
    # keep_default_na=False: keep every question as text. Otherwise pandas
    # would turn a question that is literally "null" or "N/A" into "missing".
    df = pd.read_csv(PATH, sep="\t", keep_default_na=False)

    # --- 1. What does the table look like? ---------------------------
    print("Columns:", list(df.columns))
    print(df.head(3).to_string(), "\n")

    # --- 2. How many pairs? (and why the file has more lines) --------
    with open(PATH, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    has_break = df["question1"].str.contains("\n") | df["question2"].str.contains("\n")
    print(f"Lines in the file:                   {n_lines:,}")
    print(f"Pairs (rows) pandas read:            {len(df):,}")
    print(f"Pairs with a line break in the text: {has_break.sum():,}\n")

    # --- 3. What % are duplicates? -----------------------------------
    n_dup = df["is_duplicate"].sum()
    print(f"Duplicate pairs: {n_dup:,} of {len(df):,} ({n_dup / len(df):.1%})\n")

    # --- 4. How many unique questions? -------------------------------
    # Stack the two sides into one list of (qid, question):
    #   pair 1: (1, "A") and (2, "B")  ->  rows (1, "A"), (2, "B")
    side1 = df[["qid1", "question1"]].set_axis(["qid", "question"], axis=1)
    side2 = df[["qid2", "question2"]].set_axis(["qid", "question"], axis=1)
    questions = pd.concat([side1, side2]).drop_duplicates("qid")
    print(f"Question slots (2 per pair): {2 * len(df):,}")
    print(f"Unique questions (by qid):   {len(questions):,}\n")

    # --- 5. Any empty questions? -------------------------------------
    empty = questions[questions["question"].str.strip() == ""]
    print(f"Empty questions: {len(empty)}")
    if len(empty):
        print(empty.to_string(), "\n")

    # --- 6. How long are the questions? ------------------------------
    lengths = questions["question"].map(count_tokens)
    print("Question length in tokens (unique questions):")
    print(lengths.describe(percentiles=[0.5, 0.95, 0.99]).round(1).to_string())


if __name__ == "__main__":
    main()
