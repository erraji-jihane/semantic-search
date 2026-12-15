"""step 11: train the encoders with in-batch negatives.

piece 1: training data = the duplicate pairs of one split as fixed-length
id tensors. only label-1 pairs are used: with in-batch negatives the wrong
answers come from the other pairs in the same batch, not from label-0 pairs.
piece 3: the loss. cosine of every a vs every b, / temperature, softmax per
row; cross-entropy wants pair i's partner (the diagonal) to win. symmetric:
rows (a finds b) and columns (b finds a), averaged.

run from the repo root: python src/train.py
"""

import math

import pandas as pd
import torch
import torch.nn.functional as F
import yaml

from embeddings import load_embeddings
from encoders import encode_texts
from paths import CONFIG, SPLIT_TSV


def load_pairs(split, vocab, tok_cfg):
    """duplicate pairs of `split` -> dict of int64 tensors ids_a, len_a, ids_b, len_b."""
    df = pd.read_csv(SPLIT_TSV, sep="\t", keep_default_na=False)
    dups = df[(df["split"] == split) & (df["is_duplicate"] == 1) & (df["qid1"] != df["qid2"])]
    ids_a, len_a = encode_texts(dups["question1"].tolist(), vocab, tok_cfg)
    ids_b, len_b = encode_texts(dups["question2"].tolist(), vocab, tok_cfg)
    arrays = {"ids_a": ids_a, "len_a": len_a, "ids_b": ids_b, "len_b": len_b}
    return {name: torch.from_numpy(arr).long() for name, arr in arrays.items()}


def in_batch_loss(vec_a, vec_b, temperature):
    """symmetric in-batch negatives: [n, d] x [n, d] -> scalar loss."""
    a, b = F.normalize(vec_a, dim=1), F.normalize(vec_b, dim=1)
    logits = a @ b.T / temperature  # [n, n]: cosine of every a vs every b
    target = torch.arange(len(a))  # pair i's partner sits on the diagonal
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def main():
    # hand checks, t = 0.25 (cosines become 0 or 4), 3 orthogonal unit vectors
    eye = torch.eye(3)
    good = in_batch_loss(eye, eye, 0.25)  # each partner = itself: diagonal 4, rest 0
    assert math.isclose(good.item(), -math.log(math.e ** 4 / (math.e ** 4 + 2)), rel_tol=1e-5)
    bad = in_batch_loss(eye, eye.roll(1, dims=0), 0.25)  # every partner wrong: diagonal 0
    assert math.isclose(bad.item(), -math.log(1 / (math.e ** 4 + 2)), rel_tol=1e-5)
    print(f"hand check loss: right pairs {good.item():.4f}, wrong pairs {bad.item():.4f}: OK\n")

    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    vocab, _ = load_embeddings(cfg["tokenizer"])
    id_to_tok = list(vocab)  # vocab ids are 0..n-1 in insertion order

    for split in ["train", "val"]:
        pairs = load_pairs(split, vocab, cfg["tokenizer"])
        print(f"{split:<5} pairs: {len(pairs['ids_a']):,}   ids_a {tuple(pairs['ids_a'].shape)}")

    # decode one pair back to tokens, to check ids and lengths line up
    n = int(pairs["len_a"][0]), int(pairs["len_b"][0])
    print("\nexample (val):")
    print("  a:", " ".join(id_to_tok[i] for i in pairs["ids_a"][0][:n[0]]))
    print("  b:", " ".join(id_to_tok[i] for i in pairs["ids_b"][0][:n[1]]))


if __name__ == "__main__":
    main()
