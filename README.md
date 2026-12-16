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

## Setup (fixed for every variant)

- **Data:** Quora Question Pairs, 404,288 pairs after cleaning, 537,931 unique questions.
- **Split without leakage:** questions linked by any pair form one group (union-find);
  a whole group goes to one split. 80 / 10 / 10 by questions, split seed 1234.
- **Evaluation:** the corpus is all 537,931 questions. Queries are the val or test questions
  that have at least one duplicate. recall@10 = found duplicates / min(duplicates, 10).
  Latency = encode + search of one query, median and p95 over 200 queries, budget 50 ms.
- **Tokens:** lowercase, GloVe-style regex, vocabulary from train only (min count 2,
  43,644 tokens), 40 tokens max.
- **Word vectors:** GloVe 6B 300d, frozen. bow = mean of the word vectors.
- **Training:** in-batch negatives (symmetric InfoNCE, temperature 0.05), Adam lr 0.001,
  batch 256, 5 epochs, gradient clip 1.0, 2 h budget; the epoch with the lowest val loss is kept.
- **Choices** (index settings, dropout) were made on val; final numbers are on test.

## Layout

```
configs/base.yaml        reference setup: lstm + mean + cosine + brute force
configs/variants/        one file per variant, only the line that changes
src/download_data.py     step 1   download the Quora TSV
src/explore_data.py      step 2   counts and lengths
src/clean_data.py        step 3   whitespace, empty questions
src/split_data.py        step 4   leakage-free train / val / test
src/evaluate.py          step 5   eval set + recall@k
src/tokenizer.py         step 6   tokens, vocabulary, ids
src/download_glove.py    step 7   GloVe 6B download
src/embeddings.py        step 7   embedding table (cached)
src/encoders.py          step 8   bag-of-words encoder
src/distances.py         step 9   cosine | dot | euclidean
src/indexes.py           step 9, 15   brute_force | lsh | faiss_ivf | hnsw
src/run_eval.py          step 10  one variant end to end -> recall + latency
src/models.py            steps 11-14  rnn | lstm | gru | transformer + pooling
src/train.py             step 11  training loop
src/summarize.py         step 16  results/runs.jsonl -> results/RESULTS.md
src/stress.py            step 17  shuffle, length buckets, distances, swap, scaling, curves
src/demo.py              step 18  live demo: one query, top 5 from two encoders
src/plots.py             step 19  report figures -> results/plots/
report/latex/            report.tex/.pdf (final 4-page report), slides.tex/.pdf (defense), build: tectonic report.tex
report/                  REPORT_detailed.md/.pdf (long version), REPORT.md (markdown draft), build_pdf.py
scripts/run_all.sh       every final run in one queue
data/ cache/ checkpoints/ logs/   generated, not committed
results/                 runs.jsonl (every run), stress/ (json), plots/ (png); RESULTS.md is generated
```

## Reproduce

```
python src/download_data.py && python src/clean_data.py && python src/split_data.py
python src/download_glove.py
python src/train.py --config configs/variants/encoder_gru.yaml --seed 1   # one model
python src/run_eval.py --config configs/variants/index_hnsw.yaml --split test   # one variant
bash scripts/run_all.sh                    # every Table 1 run (trains missing seeds first)
python src/summarize.py                    # Table 1 -> results/RESULTS.md
python src/stress.py shuffle distances swap scaling curves   # Table 2 + data for the figures
python src/plots.py                        # Figures 1-4 -> results/plots/
cd report/latex && tectonic report.tex && tectonic slides.tex   # final report + slides (or upload to overleaf)
python report/build_pdf.py REPORT_detailed # long version, report/REPORT_detailed.pdf
python src/demo.py "How can I learn Python fast?" --encoders lstm bow   # live demo
```

**Live swap.** Any part changes with one config line: edit `configs/base.yaml`, or pass one
variant file, e.g. `--config configs/variants/distance_dot.yaml`. Command-line flags
(`--encoder`, `--pooling`, `--distance`, `--index`, `--seed`) override the same keys.

Each `src/*.py` with a `main` runs its own hand-computed checks.

## Status

- [x] data: download, explore, clean, leakage-free split
- [x] evaluation: recall@10 + latency, checked with random and perfect rankers
- [x] encoders: bow, rnn, lstm, gru, transformer (each with a hand-computed check)
- [x] pooling: last, mean, max
- [x] distances: cosine, dot, euclidean
- [x] indexes: brute force, lsh (own code), faiss ivf, faiss hnsw
- [x] final runs: 3 seeds on test (`scripts/run_all.sh`)
- [x] results tables (`python src/summarize.py`)
- [x] stress tests, figures, live demo, one config file per variant
- [x] report (`report/REPORT.pdf`, at most 4 pages; `report/REPORT_detailed.pdf`, long version)
