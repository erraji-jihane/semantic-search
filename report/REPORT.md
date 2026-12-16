# Semantic Search over Quora Questions: Comparing Encoders, Pooling, Distances and Indexes

CSC 3310 Artificial Neural Networks, final project

## Abstract

We build a "find similar questions" engine over the 537,931 unique questions of the
Quora Question Pairs dataset. Given a new question, the engine returns the 10 most
similar questions, with a budget of 50 ms per query. The engine has four
parts that can be swapped independently: the **encoder** (bag-of-words, RNN, LSTM, GRU,
Transformer), the **pooling** (last, mean, max), the **distance** (cosine, dot,
euclidean) and the **index** (brute force, LSH, IVF, HNSW). We change one part at a time
and keep the data, the split and the training budget fixed. Each variant is measured on
recall@10 and latency on the test split, as mean ± std over 3 seeds.

On test, the gated recurrent encoders (LSTM 0.858 ± 0.001, GRU 0.857 ± 0.001) tie and beat
the plain RNN (0.842), the Transformer (0.823) and averaged GloVe vectors (0.676); the
validation ranking is unchanged. Max and mean pooling beat last-state pooling (0.829).
Cosine similarity, the same measure used in the training loss, beats dot product by a wide
margin (0.858 vs 0.259). HNSW keeps 99.5% of brute-force recall while scoring 0.4% of the
corpus, and answers in 2.3 ms instead of 37 ms. Every variant meets the 50 ms budget.

## 1. Task and data

- **Dataset:** Quora Question Pairs: 404,290 question pairs, each labelled duplicate or
  not. After dropping 2 pairs with an empty question, 404,288 pairs and 537,931 unique
  questions remain; 36.9% of the pairs are duplicates.
- **Task:** for a query question, rank all 537,931 corpus questions and return the top 10.
  A result is correct if it is a labelled duplicate of the query.
- **Cleaning:** whitespace is normalised (11 questions contain line breaks) and pairs with
  an empty question are removed. The text is otherwise unchanged.

## 2. Evaluation protocol

### 2.1 A split without leakage

A random split of the *pairs* would leak. If A–B is a training pair and A–C a test pair,
the model has already learned A during training, and B and C are likely duplicates of
each other too. So we treat questions as nodes and every pair as an edge, and find the
connected components with union-find. **A whole component always goes to one split.**

- The largest component has 8,937 questions (1.7% of the corpus). Components with more
  than 500 questions go to train, so no single group dominates val or test.
- The remaining components are shuffled (split seed 1234) and assigned until the
  question counts reach 80 / 10 / 10.
- Result: 430,345 train, 53,793 val and 53,793 test questions. A check in the code
  asserts that no pair crosses two splits.

### 2.2 Metrics

- **Corpus:** all 537,931 questions, for both val and test. This is the realistic
  setting: the engine searches everything.
- **Queries:** the val (14,689) or test (15,287) questions that have at least one
  duplicate. The query itself is removed from its own results.
- **recall@10** = |top-10 ∩ duplicates| / min(|duplicates|, 10). Two rulers check the
  code: a random ranking scores about 0%, and a ranking that returns the true answers
  scores 100%.
- **Latency:** encode + search of **one** query, which is what a user waits for. We
  report the median and p95 over 200 random queries; the budget is 50 ms.
- **Choices** (index settings, Transformer dropout) were made on **val**. Final numbers
  are on **test**.

## 3. System

```
question → tokens → GloVe vectors → ENCODER → POOLING → sentence vector (256 numbers)
                                                         → DISTANCE + INDEX → top-10
```

Every part is selected by one line of `configs/base.yaml`, or by one command-line flag.

### 3.1 Tokens and word vectors

- **Tokens:** lowercase, then a GloVe/PTB-style regex that splits "don't" into "do" +
  "n't". Questions are cut at 40 tokens; only 0.83% of training questions are longer.
- **Vocabulary:** built from the train split only (no information from val or test).
  Words seen at least twice: 43,644 entries, including `<pad>` and `<unk>`.
- **Word vectors:** GloVe 6B 300-dimensional, **frozen**. 89.0% of the vocabulary and
  about 98.5% of all tokens are covered. Unknown words get a fixed random vector with the
  same spread as GloVe.

### 3.2 Encoders

The trained encoders all read the sequence of 300-dimensional GloVe vectors and output a
256-dimensional hidden state for each word.

| encoder | idea | trainable weights |
|---|---|---|
| bow | mean of the word vectors; no training (300 dimensions) | 0 |
| RNN | h_t = tanh(W x_t + U h_(t-1) + b) | 142,848 |
| LSTM | input, forget and output gates and a cell state c_t that carries memory | 571,392 (4 × RNN) |
| GRU | reset and update gates, no separate cell state | 428,544 (3 × RNN) |
| Transformer | linear 300 → 256, sinusoidal positions, 2 layers of 4-head self-attention + feed-forward (512), padding mask | 1,131,264 |

Every encoder in `src/models.py` has a check computed by hand: an RNN step, the LSTM and
GRU gates, attention weights on a 3-word example, the padding mask and the positional
encoding.

### 3.3 Pooling

Pooling turns the per-word hidden states into one sentence vector. Padding positions are
always excluded.

- **last:** the state at the last real word.
- **mean:** the average over the real words.
- **max:** the largest value of each dimension over the real words.

### 3.4 Distances

Every distance is expressed as a similarity, where higher means closer:

- **cosine:** q·x / (‖q‖‖x‖). Corpus vectors are normalised once, at build time.
- **dot:** q·x.
- **euclidean:** −‖q − x‖² = 2 q·x − ‖x‖² − ‖q‖². The ‖x‖² values are precomputed.

### 3.5 Indexes

| index | how it searches | implementation |
|---|---|---|
| brute force | scores the query against all 537,931 vectors; exact | numpy, batched, argpartition |
| LSH | random hyperplanes: rows on the same side of every plane share a bucket, and only the query's bucket-mates (over all tables) are scored | own numpy code |
| IVF | k-means splits the corpus into 1024 cells; the query scores only its nprobe nearest cells | faiss IndexIVFFlat |
| HNSW | layered graph linking each row to about m near rows; greedy walk from the top layer down | faiss IndexHNSWFlat |

The approximate indexes re-score their candidates with the exact distance. They differ
only in which rows they consider.

## 4. Training

- **Data:** the duplicate pairs of the train split (469 batches of 256 pairs per epoch).
- **Loss:** in-batch negatives (symmetric InfoNCE). For a batch of 256 pairs (a_i, b_i),
  every a_i must pick its own b_i out of all 256 b's. The loss is a softmax over cosine
  similarity / 0.05 with cross-entropy, averaged with the same loss from b to a. The other
  255 questions in the batch serve as negatives, so no non-duplicate pairs are needed.
- **Optimiser:** Adam, lr 0.001, batch 256, 5 epochs, gradient clipping at norm 1.0, and a
  budget of 2 hours per model. Seeds control the initial weights and the batch order.
- **Early stopping:** the val loss is computed after every epoch, and the weights of the
  epoch with the lowest val loss are saved. For example, the RNN reached its best val loss
  at epoch 3 and overfitted after it.
- **Transformer dropout:** set to 0. Profiling showed that generating random dropout masks
  took 42% of each training step on the CPU. Turning it off cut a step from 3.3 s to
  1.6 s and puts the Transformer on the same footing as the recurrent encoders, which have
  no dropout. Early stopping still guards against overfitting.
- **Hardware:** two machines with the same code, config and budget.
  - Seed 0 was trained on a laptop CPU (Intel i5-1245U, no GPU): one epoch takes about
    5 min (RNN/LSTM/GRU) to 15 min (Transformer).
  - Seeds 1 and 2 were trained on a desktop with an NVIDIA GTX 1660 Ti (6 GB) and an Intel
    i7-11700: a whole 5-epoch training takes 0.5 min (RNN) to 3 min (Transformer).
  - **All test evaluations** (section 5.2) were run on the desktop, so the latencies come
    from one machine. A query is encoded on the GPU and searched on the CPU.
- **Best epochs vary by seed** (val loss): RNN at epoch 2–3 in every seed, the others
  between epoch 2 and 5. The RNN always overfits earliest.

## 5. Results

### 5.1 Validation (seed 0)

These numbers guided the choices. **Defaults:** LSTM, mean pooling, cosine, brute force.

**Encoder** (mean pooling, cosine, brute force):

| encoder | best val loss (epoch) | recall@10 | latency median |
|---|---|---|---|
| bow | — | 0.6912 | 31.5 ms |
| RNN | 0.5348 (3) | 0.8588 | 29.3 ms |
| LSTM | 0.4819 (5) | 0.8751 | 30.5 ms |
| GRU | 0.5013 (3) | 0.8747 | — † |
| Transformer | 0.5154 (4) | 0.8373 | 39.1 ms |

† Measured while the laptop was overheating; it is re-measured in the test runs.

**Pooling** (LSTM):

| pooling | best val loss | recall@10 |
|---|---|---|
| max | 0.4855 | 0.8769 |
| mean | 0.4819 | 0.8751 |
| last | 0.5131 | 0.8428 |

**Distance** (brute force):

| encoder | cosine | dot | euclidean |
|---|---|---|---|
| bow | 0.6912 | 0.0185 | 0.7002 |
| LSTM | 0.8751 | 0.2945 | 0.8175 |

**Index settings** (bow vectors, cosine, 2,000 val queries). Brute force reaches recall
0.6883:

| index | setting | recall@10 | rows scored per query | search per query |
|---|---|---|---|---|
| brute force | — | 0.6883 | 537,931 | 14.6 ms |
| LSH | 16 bits × 8 tables | 0.2937 | 282 | 0.5 ms |
| LSH | **12 bits × 16 tables** | 0.5450 | 4,660 | 8.7 ms |
| IVF | nprobe 16 | 0.5996 | 13,848 | 0.8 ms |
| IVF | **nprobe 32** | 0.6367 | 28,008 | 1.3 ms |
| HNSW | ef_search 64 | 0.6333 | 1,251 | 0.13 ms |
| HNSW | **ef_search 128** | 0.6418 | 2,176 | 0.26 ms |

The settings in bold were kept for the test runs.

### 5.2 Test (final numbers, mean ± std over seeds)

15,287 test queries against the full corpus of 537,931 questions. ± is the standard
deviation over seeds 0, 1 and 2; bow has no trained weights, so it has one run. All test
runs were made on one machine (section 4), so the latencies are comparable. The same tables
are in `results/RESULTS.md`.

**Encoder** (mean pooling, cosine, brute force):

| encoder | recall@10 | seeds | latency median | p95 |
|---|---|---|---|---|
| LSTM | **0.8577 ± 0.0009** | 3 | 37.3 ms | 42.0 ms |
| GRU | 0.8569 ± 0.0005 | 3 | 36.2 ms | 39.7 ms |
| RNN | 0.8419 ± 0.0012 | 3 | 35.8 ms | 38.4 ms |
| Transformer | 0.8226 ± 0.0027 | 3 | 36.6 ms | 39.8 ms |
| bow | 0.6764 | 1 | 28.3 ms | 29.6 ms |

**Pooling** (LSTM, cosine, brute force):

| pooling | recall@10 | seeds | latency median | p95 |
|---|---|---|---|---|
| max | **0.8605 ± 0.0028** | 3 | 37.6 ms | 44.9 ms |
| mean | 0.8577 ± 0.0009 | 3 | 37.3 ms | 42.0 ms |
| last | 0.8292 ± 0.0030 | 3 | 38.5 ms | 43.2 ms |

**Distance** (mean pooling, brute force):

| encoder | cosine | dot | euclidean |
|---|---|---|---|
| bow (1 run) | 0.6764 | 0.0170 | **0.6818** |
| LSTM (3 seeds) | **0.8577 ± 0.0009** | 0.2587 ± 0.0199 | 0.8047 ± 0.0014 |

**Index** (LSTM, mean pooling, cosine; settings from section 5.1):

| index | recall@10 | share of brute-force recall | rows scored per query | latency median | p95 |
|---|---|---|---|---|---|
| brute force | 0.8577 ± 0.0009 | 100% | 537,931 | 37.3 ms | 42.0 ms |
| HNSW | 0.8538 ± 0.0012 | 99.5% | 1,988 | **2.3 ms** | 5.0 ms |
| IVF | 0.8405 ± 0.0004 | 98.0% | 17,274 | 4.3 ms | 7.5 ms |
| LSH | 0.7093 ± 0.0025 | 82.7% | 3,085 | 5.6 ms | 8.3 ms |

**Best pooling with the best index** (LSTM, cosine). Max pooling had the highest
brute-force recall, so it was also run with HNSW:

| pooling | index | recall@10 | share of brute-force recall | latency median | p95 |
|---|---|---|---|---|---|
| max | brute force | **0.8605 ± 0.0028** | 100% | 37.6 ms | 44.9 ms |
| max | HNSW | 0.8556 ± 0.0032 | 99.4% | 2.7 ms | 8.3 ms |
| mean | HNSW | 0.8538 ± 0.0012 | 99.5% | 2.3 ms | 5.0 ms |

- With brute force, max beats mean in every seed (by 0.0003, 0.0014 and 0.0067).
- With HNSW, max is ahead on average by 0.0018, which is less than one standard deviation,
  and it is behind on seed 0. So with HNSW, max and mean pooling are effectively tied.
- **Recommended engine: LSTM + max pooling + cosine + HNSW**, 0.856 recall@10 in 2.7 ms.
  LSTM + mean pooling + HNSW is an equally good choice, with steadier results across seeds
  and lower p95 latency.

**What the test runs show**
- **The validation ranking holds on test.** LSTM ≈ GRU > RNN > Transformer ≫ bow. Every
  test recall is 0.015–0.018 lower than on val, for all encoders alike, so the test
  queries are slightly harder but the order does not change.
- **LSTM and GRU are tied.** Their gap (0.0008) is smaller than the spread between seeds.
  The RNN is 0.016 behind and the Transformer 0.035 behind: both gaps are more than ten
  standard deviations, so they are real.
- **Max pooling is slightly ahead of mean** (0.0028, about one standard deviation), so the
  two are close; **last** is clearly worse (−0.029).
- **Dot product is unstable as well as bad.** Its standard deviation (0.020) is 20 times
  that of cosine: the vector lengths were never trained, so each seed ends up with
  different, arbitrary lengths.
- **HNSW keeps 99.5% of brute-force recall** while scoring 0.37% of the corpus, and
  answers 16 times faster (2.3 ms vs 37.3 ms). This is higher than the 93% measured on bow
  vectors in section 5.1: trained vectors form tighter neighbourhoods, which the graph walk
  finds more easily.
- **Every variant meets the 50 ms budget**, at the median and at p95 (largest p95: 44.9 ms).

## 6. Discussion

**Gates matter more than size.**
- LSTM and GRU beat the plain RNN, although all three see exactly the same data.
- The gates let the gradient and the memory pass through many steps, which reduces the
  vanishing-gradient problem. The RNN also overfitted after epoch 3.
- The GRU matches the LSTM with 25% fewer weights.

**The Transformer is data-hungry.**
- It has the most weights (1.13M), yet it scores below the RNN on recall@10.
- A recurrent model gets word order for free from reading in sequence. A Transformer has
  to learn order from the positional encoding, and about 120k training pairs is very little
  data for that. Pretrained Transformers (e.g. BERT) solve this with billions of words of
  pretraining.
- Its val loss is better than the RNN's while its recall is worse. The val loss compares
  each question with 255 batch negatives, while recall@10 compares it with 537,930
  questions. The two can disagree.

**Pooling.**
- Last-state pooling is clearly worst: the final state has to carry the whole question,
  and early words fade.
- Mean and max pooling use every position; max keeps the strongest signal of each feature.

**The distance must match the loss.**
- The encoders were trained with cosine, so only the *direction* of a vector was trained,
  and its length is arbitrary. Dot product mixes that arbitrary length into the ranking:
  the LSTM drops from 0.875 to 0.295.
- For bow, dot product collapses to 0.019. Questions of a single word are not averaged,
  so they keep long vectors and become **hubs** that rank first for every query.
- Euclidean penalises length differences instead of rewarding length, so it hurts much
  less.

**Approximate search.**
- Every approximate index trades recall for speed through one setting: nprobe for IVF,
  ef_search for HNSW, bits and tables for LSH.
- HNSW gives the best trade-off: on test with LSTM vectors, 99.5% of brute-force recall
  from 0.4% of the rows (93% with bow vectors on val).
- LSH is the weakest because its random planes ignore where the data lies. GloVe averages
  all point in a similar direction (the mean vector has length 3.2, while a typical row has
  length 3.6). Planes through the origin therefore put about 45,000 rows into a query's
  bucket. Moving the planes through the corpus mean reduced this to about 36 rows; this
  fix is part of the final code.
- With 538k vectors, brute force alone already fits the 50 ms budget on this CPU. The
  approximate indexes matter for larger corpora or tighter budgets.

## 7. Limitations

- **Two machines.** Seed 0 was trained on a CPU and seeds 1 and 2 on a GPU. The code,
  config, data and budget are identical, and the spread between seeds stays small (at most
  0.003 recall for cosine), but GPU and CPU arithmetic are not bit-identical. Latencies
  include a GPU encode of the query, so they are lower than a CPU-only deployment would
  see; validation latencies (section 5.1) were measured on the laptop and are not directly
  comparable with the test latencies.
- **Seeds.** Every trained variant has 3 seeds, which gives a rough standard deviation,
  not a confidence interval.
- **Frozen GloVe embeddings.** Fine-tuning the word vectors, or using a pretrained
  sentence encoder, would likely raise every number. We kept them frozen so that the
  comparison isolates the encoder.
- **Index settings were tuned on bow vectors** and reused for the LSTM; they may not be
  the best settings for trained vectors.

## 8. Reproducibility

Every step is a script with built-in checks computed by hand:

```
python src/download_data.py && python src/clean_data.py && python src/split_data.py
python src/download_glove.py
bash scripts/run_all.sh          # trains the missing checkpoints, runs every test evaluation
python src/summarize.py          # results/runs.jsonl -> results/RESULTS.md
```

Code: https://github.com/erraji-jihane/semantic-search
