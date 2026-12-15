# Semantic search over Quora questions

A "find similar questions" engine: given a new question, return the 10 most similar
existing questions from a corpus of about 500k, in under 50 ms.

The goal is a fair comparison, not just one engine. The engine is built from four
interchangeable parts. We swap one part at a time and measure how much each one changes
**quality** (recall@10) and **speed** (latency).

## The pipeline

```
question text -> Encoder -> Sentence vector -> Distance -> Index -> top-10 matches

Encoder:          bow | rnn | lstm | gru | transformer
Sentence vector:  last | mean | max   (pooling)
Distance:         cosine | dot | euclidean
Index:            brute_force | lsh | faiss_ivf | hnsw
```

## Rules for a fair comparison

- Swapping any part is a one-line change in a config file.
- Change one part at a time.
- Data, train/val/test split and training budget are the same for every variant.
- Every number is reported as mean ± std over 3 seeds.

## Layout (grows as parts are built)

```
configs/base.yaml   default setup that every variant starts from
data/               downloaded data (not committed)
results/            tables and plots
```

## Status

- [x] Part 0: repo skeleton and base config
