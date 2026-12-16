"""shared data paths, relative to the repo root."""

from pathlib import Path

CONFIG = Path("configs/base.yaml")

RAW_TSV = Path("data/raw/quora_duplicate_questions.tsv")  # step 1 output, never modified
CLEAN_TSV = Path("data/processed/quora_pairs_clean.tsv")  # step 3 output, rebuildable
SPLIT_TSV = Path("data/processed/pairs_split.tsv")  # step 4 output: clean pairs + split column

GLOVE_ZIP = Path("data/glove/glove.6B.zip")  # step 7 download, read in place (never unpacked)

# step 7 cache, rebuilt by src/embeddings.py; row i of the table = vocab id i
VOCAB_JSON = Path("cache/vocab.json")
EMB_NPY = Path("cache/embeddings.npy")

CHECKPOINTS = Path("checkpoints")  # step 11 trained weights, one .pt per variant + seed

RESULTS = Path("results/runs.jsonl")  # one json line per run_eval run, kept in git
VECTORS = Path("cache/vectors")  # encoded corpus per trained model, reused across distances / indexes / splits
