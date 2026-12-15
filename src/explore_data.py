"""step 2: basic stats of the raw quora tsv (read only, saves nothing).

run from the repo root: python src/explore_data.py
"""

import re

import pandas as pd

from paths import RAW_TSV

TOKEN_RE = re.compile(r"\w+|[^\w\s]")  # a word, or a single punctuation mark


def count_tokens(text):
    """rough token count for length stats; the real tokenizer is a later step."""
    return len(TOKEN_RE.findall(text.lower()))


def main():
    # keep_default_na=False: questions like "null" or "N/A" stay text, not NaN
    df = pd.read_csv(RAW_TSV, sep="\t", keep_default_na=False)

    # 1. layout
    print("Columns:", list(df.columns))
    print(df.head(3).to_string(), "\n")

    # 2. pairs vs physical lines: quoted questions can contain \n
    with open(RAW_TSV, encoding="utf-8") as f:
        n_lines = sum(1 for _ in f)
    has_break = df["question1"].str.contains("\n") | df["question2"].str.contains("\n")
    print(f"Lines in the file:                   {n_lines:,}")
    print(f"Pairs (rows) pandas read:            {len(df):,}")
    print(f"Pairs with a line break in the text: {has_break.sum():,}\n")

    # 3. label balance
    n_dup = df["is_duplicate"].sum()
    dup_rate = n_dup / len(df)
    print(f"Duplicate pairs: {n_dup:,} of {len(df):,} ({dup_rate:.1%})\n")

    # 4. unique questions: stack both sides of each pair, dedupe on qid
    side1 = df[["qid1", "question1"]].set_axis(["qid", "question"], axis=1)
    side2 = df[["qid2", "question2"]].set_axis(["qid", "question"], axis=1)
    questions = pd.concat([side1, side2]).drop_duplicates("qid")
    print(f"Question slots (2 per pair): {2 * len(df):,}")
    print(f"Unique questions (by qid):   {len(questions):,}\n")

    # 5. empty questions (after trimming whitespace)
    empty = questions[questions["question"].str.strip() == ""]
    print(f"Empty questions: {len(empty)}")
    if len(empty):
        print(empty.to_string(), "\n")

    # 6. length distribution over unique questions (p95 / p99 guide max_len)
    lengths = questions["question"].map(count_tokens)
    print("Question length in tokens (unique questions):")
    print(lengths.describe(percentiles=[0.5, 0.95, 0.99]).round(1).to_string())


if __name__ == "__main__":
    main()
