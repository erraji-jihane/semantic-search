"""step 6: text -> tokens -> ids, shared by every encoder.

piece 1: tokenize.

run from the repo root: python src/tokenizer.py
"""

import re

import yaml

from paths import CONFIG

# glove-style (stanford / ptb) split: clitics n't and 's are their own tokens
#   "don't" -> do | n't     "what's" -> what | 's     "c++?" -> c | + | + | ?
TOKEN_RE = re.compile(r"\w+(?=n't)|n't|'\w+|\w+|[^\w\s]")


def tokenize(text, lowercase=True):
    """split a question into word, clitic and punctuation tokens."""
    text = text.replace("’", "'")  # curly apostrophe -> straight, so "don’t" splits like "don't"
    if lowercase:
        text = text.lower()
    return TOKEN_RE.findall(text)


def main():
    with open(CONFIG) as f:
        lowercase = yaml.safe_load(f)["tokenizer"]["lowercase"]

    # hand check
    assert tokenize("How can I learn Python?") == ["how", "can", "i", "learn", "python", "?"]
    assert tokenize("I don’t know what's C++") == ["i", "do", "n't", "know", "what", "'s", "c", "+", "+"]
    print("hand check: OK\n")

    for text in ["How can I learn Python?",
                 "What's the best way? I don't know.",
                 "Is C++ harder than Java?",
                 "What does manipulation means?"]:
        print(f"{text!r:40} -> {' | '.join(tokenize(text, lowercase))}")


if __name__ == "__main__":
    main()
