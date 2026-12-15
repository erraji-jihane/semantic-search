"""step 7: glove 300-d vectors for our vocabulary -> embedding table (vocab_size x 300).

row i = vector of vocab id i. <pad> = zeros; tokens glove knows = their glove
vector; tokens glove lacks (incl. <unk>) = small random vectors training can move.
vocab + table are cached in cache/, so the 1 GB glove text is read once.
re-run after any change to the tokenizer config.

run from the repo root: python src/embeddings.py
"""

import json
import sys
import zipfile

import numpy as np
import pandas as pd
import yaml

from paths import CONFIG, EMB_NPY, GLOVE_ZIP, SPLIT_TSV, VOCAB_JSON
from tokenizer import PAD, build_vocab, split_questions, tokenize

GLOVE_FILE = "glove.6B.300d.txt"
DIM = 300
INIT_SEED = 0  # fixed: the table is part of the shared pipeline, not a training run
VOCAB_KEYS = ("lowercase", "min_freq")  # the only tokenizer settings that change the vocab


def vocab_settings(tokenizer_cfg):
    """the part of the tokenizer config that decides token -> id (max_len / truncate do not)."""
    return {k: tokenizer_cfg[k] for k in VOCAB_KEYS}


def load_glove(vocab):
    """glove vectors for tokens in `vocab` only, streamed line by line from the zip."""
    found = {}
    with zipfile.ZipFile(GLOVE_ZIP) as z, z.open(GLOVE_FILE) as f:
        for line in f:  # "word v1 v2 ... v300"
            word, rest = line.decode("utf-8").rstrip().split(" ", 1)
            if word in vocab:
                vec = np.array(rest.split(" "), dtype=np.float32)
                assert vec.shape == (DIM,), f"{word}: {vec.shape}"
                found[word] = vec
    return found


def build_table(vocab, glove):
    """vocab_size x DIM float32: glove rows where known, random elsewhere, zeros for <pad>."""
    rng = np.random.default_rng(INIT_SEED)
    std = np.stack(list(glove.values())).std()  # random rows on the same scale as glove
    table = rng.normal(0.0, std, size=(len(vocab), DIM)).astype(np.float32)
    for tok, i in vocab.items():
        if tok in glove:
            table[i] = glove[tok]
    table[vocab[PAD]] = 0.0
    return table


def load_embeddings(tokenizer_cfg):
    """cached (vocab, table); refuses a cache built with other vocab settings."""
    with open(VOCAB_JSON, encoding="utf-8") as f:
        cached = json.load(f)
    wanted = vocab_settings(tokenizer_cfg)
    if cached["tokenizer"] != wanted:  # e.g. min_freq changed -> ids no longer match
        raise RuntimeError(f"stale cache: built with {cached['tokenizer']}, config has "
                           f"{wanted}; re-run python src/embeddings.py")
    vocab, table = cached["vocab"], np.load(EMB_NPY)
    assert table.shape == (len(vocab), DIM), table.shape  # row i must be vocab id i
    return vocab, table


def cosine(a, b):
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")  # windows console: print any character, e.g. ₹
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)["tokenizer"]
    df = pd.read_csv(SPLIT_TSV, sep="\t", keep_default_na=False)
    vocab = build_vocab(split_questions(df, "train"), cfg["lowercase"], cfg["min_freq"])

    print(f"reading {GLOVE_FILE} from the zip ...")
    glove = load_glove(vocab)
    table = build_table(vocab, glove)

    # coverage: share of the vocab, and of real tokens, that get a glove vector
    n_words = len(vocab) - 2  # without <pad> <unk>
    print(f"\nvocab tokens with a glove vector: {len(glove):,} of {n_words:,} ({len(glove) / n_words:.1%})")
    for split in ["train", "val", "test"]:
        toks = [t for q in split_questions(df, split) for t in tokenize(q, cfg["lowercase"])]
        hit = sum(t in glove for t in toks)
        print(f"{split:<5} tokens with a glove vector: {hit / len(toks):.2%}")

    missing = [t for t in list(vocab)[2:] if t not in glove][:15]  # vocab is frequency-sorted
    print("most frequent tokens glove lacks:", " ".join(missing))

    # sanity: similar words should be closer than unrelated ones
    for a, b, c in [("learn", "study", "banana"), ("python", "java", "cat")]:
        if all(w in glove for w in (a, b, c)):
            print(f"cos({a}, {b}) = {cosine(table[vocab[a]], table[vocab[b]]):.2f}   "
                  f"cos({a}, {c}) = {cosine(table[vocab[a]], table[vocab[c]]):.2f}")

    VOCAB_JSON.parent.mkdir(parents=True, exist_ok=True)
    with open(VOCAB_JSON, "w", encoding="utf-8") as f:
        json.dump({"tokenizer": vocab_settings(cfg), "vocab": vocab}, f)  # to spot a stale cache
    np.save(EMB_NPY, table)
    print(f"\nSaved {VOCAB_JSON} and {EMB_NPY} (table {table.shape[0]:,} x {table.shape[1]})")


if __name__ == "__main__":
    main()
