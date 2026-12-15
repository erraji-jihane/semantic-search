"""shared data paths, relative to the repo root."""

from pathlib import Path

RAW_TSV = Path("data/raw/quora_duplicate_questions.tsv")  # step 1 output, never modified
CLEAN_TSV = Path("data/processed/quora_pairs_clean.tsv")  # step 3 output, rebuildable
