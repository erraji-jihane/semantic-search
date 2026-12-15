"""step 6: text -> tokens -> ids, shared by every encoder.

piece 1: tokenize.
piece 2: vocabulary from the train split only (val / test words may be <unk>).
piece 3: encode, ids padded / truncated to a fixed max_len.

run from the repo root: python src/tokenizer.py
"""

import re
from collections import Counter

import pandas as pd
import yaml

from paths import CONFIG, SPLIT_TSV

PAD, UNK = "<pad>", "<unk>"  # reserved ids 0 and 1

# glove-style (stanford / ptb) split: clitics n't and 's are their own tokens
#   "don't" -> do | n't     "what's" -> what | 's     "c++?" -> c | + | + | ?
TOKEN_RE = re.compile(r"\w+(?=n't)|n't|'\w+|\w+|[^\w\s]")


def tokenize(text, lowercase=True):
    """split a question into word, clitic and punctuation tokens."""
    text = text.replace("’", "'")  # curly apostrophe -> straight, so "don’t" splits like "don't"
    if lowercase:
        text = text.lower()
    return TOKEN_RE.findall(text)


def build_vocab(texts, lowercase=True, min_freq=2):
    """token -> id from `texts`; ids sorted by frequency, 0 / 1 = <pad> / <unk>."""
    counts = Counter(tok for text in texts for tok in tokenize(text, lowercase))
    kept = [tok for tok, c in counts.items() if c >= min_freq]
    kept.sort(key=lambda tok: (-counts[tok], tok))  # frequency desc, ties alphabetical: deterministic
    vocab = {PAD: 0, UNK: 1}
    for tok in kept:
        vocab[tok] = len(vocab)
    return vocab


def encode(text, vocab, max_len, lowercase=True, truncate="end"):
    """text -> (max_len ids, real length); unknown tokens -> <unk>, padding -> <pad>.

    the real length (<= max_len) marks where padding starts; last pooling needs it.
    """
    if truncate not in ("end", "start"):
        raise ValueError(f"truncate must be 'end' or 'start', got {truncate!r}")
    ids = [vocab.get(tok, vocab[UNK]) for tok in tokenize(text, lowercase)]
    if len(ids) > max_len:
        ids = ids[:max_len] if truncate == "end" else ids[-max_len:]
    length = len(ids)
    return ids + [vocab[PAD]] * (max_len - length), length


def split_questions(df, split):
    """unique question texts of one split (each question counted once, not per pair)."""
    part = df[df["split"] == split]
    side1 = part[["qid1", "question1"]].set_axis(["qid", "question"], axis=1)
    side2 = part[["qid2", "question2"]].set_axis(["qid", "question"], axis=1)
    return pd.concat([side1, side2]).drop_duplicates("qid")["question"].tolist()


def main():
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)["tokenizer"]
    lowercase = cfg["lowercase"]

    # hand check
    assert tokenize("How can I learn Python?") == ["how", "can", "i", "learn", "python", "?"]
    assert tokenize("I don’t know what's C++") == ["i", "do", "n't", "know", "what", "'s", "c", "+", "+"]
    toy = {PAD: 0, UNK: 1, "how": 2, "to": 3, "learn": 4, "?": 5}
    assert encode("How to learn Python?", toy, 6) == ([2, 3, 4, 1, 5, 0], 5)  # python -> <unk>, 1 pad
    assert encode("How to learn Python?", toy, 3) == ([2, 3, 4], 3)  # truncate end: keep start
    assert encode("How to learn Python?", toy, 3, truncate="start") == ([4, 1, 5], 3)  # keep end
    print("hand check: OK\n")

    for text in ["How can I learn Python?",
                 "What's the best way? I don't know.",
                 "Is C++ harder than Java?",
                 "What does manipulation means?"]:
        print(f"{text!r:40} -> {' | '.join(tokenize(text, lowercase))}")

    # vocabulary from train questions only
    df = pd.read_csv(SPLIT_TSV, sep="\t", keep_default_na=False)
    vocab = build_vocab(split_questions(df, "train"), lowercase, cfg["min_freq"])
    print(f"\nvocab size (min_freq {cfg['min_freq']}, incl. <pad> <unk>): {len(vocab):,}")
    print("most frequent:", " ".join(list(vocab)[2:12]))

    # share of tokens with no id of their own, per split
    for split in ["train", "val", "test"]:
        toks = [tok for text in split_questions(df, split) for tok in tokenize(text, lowercase)]
        n_unk = sum(tok not in vocab for tok in toks)
        print(f"{split:<5} tokens: {len(toks):>9,}   <unk>: {n_unk:>7,} ({n_unk / len(toks):.2%})")

    # encoding with the real vocab and the config's max_len / truncate
    max_len, truncate = cfg["max_len"], cfg["truncate"]
    ids, length = encode("How can I learn Python?", vocab, max_len, lowercase, truncate)
    print(f"\n'How can I learn Python?' -> length {length}, ids {ids[:8]} ... ({len(ids)} ids)")

    train = split_questions(df, "train")
    n_cut = sum(len(tokenize(text, lowercase)) > max_len for text in train)
    print(f"train questions longer than max_len {max_len} (truncated at the {truncate}): "
          f"{n_cut:,} of {len(train):,} ({n_cut / len(train):.2%})")


if __name__ == "__main__":
    main()
