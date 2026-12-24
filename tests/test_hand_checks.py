"""The hand-computed checks that need no downloaded data, run on every push."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import distances  # noqa: E402
import indexes  # noqa: E402
from evaluate import recall_at_k  # noqa: E402
from tokenizer import PAD, UNK, encode, tokenize  # noqa: E402


def test_distances():
    distances.main()


def test_indexes():
    indexes.main()


def test_recall_at_k():
    got = recall_at_k({1: [1, 2, 9], 4: [8, 5], 6: [7, 8]}, {1: {2, 3}, 4: {5}, 6: {7, 8, 9}}, k=2)
    assert abs(got - 2.5 / 3) < 1e-9


def test_tokenizer():
    assert tokenize("How can I learn Python?") == ["how", "can", "i", "learn", "python", "?"]
    vocab = {PAD: 0, UNK: 1, "how": 2, "to": 3, "learn": 4, "?": 5}
    assert encode("How to learn Python?", vocab, 6) == ([2, 3, 4, 1, 5, 0], 5)
