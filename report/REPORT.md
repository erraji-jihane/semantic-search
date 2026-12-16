# Semantic search engine: which encoder, which distance, which index?

<p class="sub">CSC 3310 Artificial Neural Networks · Final examination, project 1<br>
<b>Jihane Erraji</b> (146126) · <b>Fatima Zahrae El Bchiker</b> (155574) · <b>Wissal Souilah</b> (156645)<br>
code: <a href="https://github.com/erraji-jihane/semantic-search">https://github.com/erraji-jihane/semantic-search</a> (every number below is reproduced by the README;
a longer version is <code>report/REPORT_detailed.pdf</code>)</p>

**Summary.** We built a "find similar questions" engine over all 537,931 Quora questions:
a query must return its 10 best matches in under 50 ms. The engine is one pipeline with four
swappable parts (encoder → pooling → distance → index); we changed one part at a time and
kept the data, the split and the training budget fixed. **The encoder sets the quality**
(recall@10 from 0.676 for averaged GloVe vectors to 0.858 for the LSTM), **the distance can
destroy it** (dot product: 0.259), and **the index sets the speed**: HNSW answers in 2.3 ms
instead of 37 ms while losing 0.004 recall. Recommended engine: **LSTM + max pooling +
cosine + HNSW**, recall@10 0.856 in 2.7 ms median (8.3 ms p95) over 538k questions; LSTM +
mean pooling + HNSW is tied (0.854, 2.3 ms) and steadier across seeds.

## 1. Setup: what is fixed for every variant

- **Data.** Quora Question Pairs: 404,288 pairs after cleaning (2 had an empty question),
  537,931 unique questions. **Split without leakage:** questions are nodes, pairs are edges;
  each connected component (union-find) goes to one split, 80/10/10 by questions. A random
  split of pairs would leak: if A–B is in train and A–C in test, the model has already seen A.
- **Evaluation.** Corpus = all 537,931 questions. Test queries = the 15,287 test questions
  with at least one duplicate (the query itself is removed from its results).
  recall@10 = |top-10 ∩ duplicates| / min(|duplicates|, 10). Latency = encode + search of one
  query, median and p95 over 200 queries. Choices (index settings, dropout) were made on val.
- **Encoders.** Frozen GloVe 6B 300-d word vectors (vocabulary from train only, 43,644
  tokens, 40 tokens max). bow = mean of the word vectors; RNN, LSTM, GRU (d = 256) and a
  2-layer, 4-head Transformer (d = 256, sinusoidal positions, padding mask).
- **Siamese training.** Both questions of a pair go through the same encoder. Contrastive
  loss with in-batch negatives: in a batch of 256 duplicate pairs, each question must pick its
  partner among the 256 candidates (softmax over cosine / 0.05, cross-entropy, both
  directions). Adam (lr 0.001), 5 epochs, gradient clipping 1.0, ≤ 2 h per variant, the epoch
  with the lowest val loss is kept (early stopping). Seeds 0, 1, 2.
- **Fair swaps.** Every part is one line of `configs/base.yaml`, or one file of
  `configs/variants/` (e.g. `encoder: {name: gru}`). All test runs of Table 1 ran on one
  machine (GTX 1660 Ti for encoding, CPU for search).

## 2. Which part decides quality and speed

**Table 1.** Test recall@10 (mean ± std over 3 seeds; bow has no weights, so 1 run) and
latency. The reference is LSTM + mean + cosine + brute force; each block changes one part.

| part | variant | recall@10 | median ms | p95 ms |
|---|---|---|---|---|
| encoder | **LSTM** | **0.8577 ± 0.0009** | 37.3 | 42.0 |
| | GRU | 0.8569 ± 0.0005 | 36.2 | 39.7 |
| | RNN | 0.8419 ± 0.0012 | 35.8 | 38.4 |
| | Transformer | 0.8226 ± 0.0027 | 36.6 | 39.8 |
| | bow (GloVe mean) | 0.6764 | 28.3 | 29.6 |
| pooling (LSTM) | **max** | **0.8605 ± 0.0028** | 37.6 | 44.9 |
| | mean | 0.8577 ± 0.0009 | 37.3 | 42.0 |
| | last state | 0.8292 ± 0.0030 | 38.5 | 43.2 |
| distance (LSTM) | **cosine** | **0.8577 ± 0.0009** | 37.3 | 42.0 |
| | euclidean | 0.8047 ± 0.0014 | 37.5 | 42.0 |
| | dot product | 0.2587 ± 0.0199 | 36.0 | 40.3 |
| index (LSTM) | brute force (537,931 scored) | 0.8577 ± 0.0009 | 37.3 | 42.0 |
| | **HNSW** (1,988 scored) | **0.8538 ± 0.0012** | **2.3** | **5.0** |
| | FAISS IVF (17,274 scored) | 0.8405 ± 0.0004 | 4.3 | 7.5 |
| | LSH, NumPy (3,085 scored) | 0.7093 ± 0.0025 | 5.6 | 8.3 |
| best pair | **LSTM + max pooling + HNSW** | **0.8556 ± 0.0032** | **2.7** | 8.3 |

The seed spread is small (≤ 0.003 for every cosine variant), so gaps larger than about 0.01
are real. LSTM and GRU are tied (gap 0.0008); both beat the RNN (−0.016) and the Transformer
(−0.035), and every trained encoder beats bow by ≥ 0.15. Max pooling beats mean with brute force in all
3 seeds (by 0.0003–0.0067); with HNSW it is ahead by only 0.0018 on average, less than one
standard deviation, and behind on seed 0, so with HNSW the two poolings are tied.

<img src="../results/plots/recall_vs_latency.png" class="fig">
<p class="cap"><b>Figure 1.</b> Recall@10 vs latency, one curve per encoder × index; each point is one
index setting (HNSW ef_search, IVF nprobe, LSH bits × tables), ★ = exact brute force. Seed-0 models,
all 15,287 test queries, same machine as Table 1.</p>

**The best encoder still wins once the index is approximate (Figure 1).** With HNSW the
encoder ranking is the same at every ef_search (LSTM ≥ GRU > RNN > Transformer ≫ bow), and
every trained encoder keeps **99.5–99.7%** of its brute-force recall at ef_search = 128; IVF
at nprobe = 64 keeps 98.6–99.1%. bow keeps only 93% with HNSW: its averaged vectors are
crowded in one direction, so the graph's neighbourhoods are less clear. Two effects change
the picture at the fast end. (1) Once search takes < 1 ms, **encoding dominates latency**:
the LSTM spends 1.32 of its 1.76 ms encoding, so the RNN (0.47 ms encode) is the only trained
encoder under 1 ms (0.840 at 0.97 ms), and at equal latency it is the better choice there.
(2) **LSH compresses the ranking**: it keeps only 88–93% of brute-force recall, and at its
coarsest setting (14 bits × 8 tables) the Transformer is best (0.527 vs 0.478 for the LSTM).
So the quality order of the encoders survives a good index, but a poor index can hide it.
Below 2 ms the IVF points zig-zag because single-query timings are within noise.

## 3. Why the encoders differ: word order, length and pooling

<div class="right"><img src="../results/plots/shuffle.png" style="width:100%"><p class="cap"><b>Figure 2.</b> Test recall@10 with the words of each query in the original order (●) and shuffled (○); seed 0.</p></div>

**Word order (Figure 2).** We shuffled the words inside every test query and searched the
unchanged corpus. bow cannot see order, so its recall is identical (0.677). The LSTM and GRU
lose the most (−0.037, 4.3% of their recall), the RNN and the Transformer half as much
(−0.017). The gated networks use word order the most; the Transformer only sees order
through the sinusoidal positions added to its inputs, and with frozen inputs and ≈120k
pairs it learned to rely on them little, so its attention acts partly like a learned,
weighted bag of words. Even shuffled, every trained encoder stays far above bow (0.80–0.82 vs
0.68): most of the gain over averaging comes from learning **which words matter**, and order
adds the last 2–4%.

<img src="../results/plots/length_buckets.png" class="fig">
<p class="cap"><b>Figure 3.</b> Test recall@10 by query length (tokens; n = queries per bucket),
seed 0. Left: encoders with mean pooling. Right: LSTM with last-state, mean and max pooling.</p>

**Length (Figure 3, left).** Recall falls with length for every encoder, and the curves
**separate from about 12 tokens on**. Up to 11 tokens the RNN, LSTM and GRU are within 0.015
of each other; at 21–40 tokens the LSTM and GRU reach 0.83 while the RNN drops to 0.80
(gap 0.015 → 0.035). This is the vanishing gradient: the RNN's gradient shrinks at every
step back, so it cannot learn to keep early words, while the LSTM cell state (∂c<sub>t</sub>/∂c<sub>t−1</sub>
= f ≈ 1) and the GRU update gate pass them on. The RNN's sensitivity to word order also
fades with length (shuffle drop 0.026 at 1–5 tokens, 0.004 at 21–40): on long questions it
behaves more like a bag of recent words. The Transformer is lowest at every length, and its
gap widens (0.044 → 0.078). bow falls steeply (0.76 → 0.64): averaging more words dilutes
the few that carry the meaning.

**Pooling on long questions (Figure 3, right).** For the LSTM, the last hidden state is
worse than mean pooling at every length, and the gap grows from 0.018 (1–5 tokens) to
**0.124 at 21–40 tokens** (0.704 vs 0.828). The last state must carry the whole question
through every step, so the beginning fades; mean and max pooling read every position
directly, which also gives the gradient a short path to each word. Max pooling is the best
on long questions (0.840): it keeps the strongest signal of each feature wherever it occurs.

## 4. Distances and vector spaces

**Table 2.** Share of test queries whose top-10 **set** is identical between two distances,
on the raw encoder outputs and after scaling every vector to length 1 (seed 0).

| vectors | recall@10: cosine / dot / euclidean | cosine = dot | cosine = euclidean | dot = euclidean |
|---|---|---|---|---|
| LSTM, raw | 0.858 / 0.279 / 0.803 | 0% | 5.0% | 0% |
| LSTM, unit length | 0.858 / 0.858 / 0.858 | 99.9% | 99.6% | 99.6% |
| bow, raw | 0.676 / 0.017 / 0.682 | 0% | 14.1% | 0% |
| bow, unit length | 0.676 / 0.676 / 0.676 | 99.2% | 99.4% | 99.0% |

**When are the top-10 lists identical? When every vector has the same length.**
‖q − x‖² = ‖q‖² + ‖x‖² − 2 q·x, and cos(q, x) = q·x / (‖q‖‖x‖). If ‖x‖ = 1 for every corpus
vector, then −‖q − x‖², q·x and cos(q, x) differ only by terms that are the same for all x
(‖q‖² and ‖q‖), so the three rankings are the same. On unit vectors the recalls match to four
decimals; the 0.1–1% of lists that differ are float32 ties between (near-)identical corpus
vectors, more often for bow, where questions with the same words get exactly the same
average. On raw vectors the lists are almost never the same. Dot product rewards length: the
siamese loss only trained the **direction** of the vectors (it normalizes them), so their
length is an untrained by-product that differs from seed to seed (dot: 0.259 ± 0.020), and for
bow the longest averages, one-word questions like "i" or "My", become **hubs** that top every
list (recall 0.017). Euclidean penalizes length differences instead of rewarding them, so it
hurts less (−0.055). Rule: **search with the similarity the loss was trained with**, or
normalize first; then the distance choice no longer matters.

**Same size is not the same space.** We built an index from Transformer vectors and
queried it with GRU vectors of the same questions (both 256-d). Recall@10 falls from 0.821
(Transformer queries) to **0.000**: the cosine between a question's GRU and Transformer
vector is 0.009 on average, so the two are unrelated directions. The loss only compares
vectors *within* one encoder, and cosine does not change under a rotation, so each
training run ends in its own, arbitrarily rotated coordinate system. Fitting one orthogonal
rotation W on 50,000 **train** questions (Procrustes: W = UVᵀ from the SVD of GᵀT) maps
GRU vectors into the Transformer space: recall rises to **0.738** (90% of the Transformer's
own) and the cosine to 0.707. Rule: an index must be rebuilt (or re-aligned) whenever the
encoder changes, even if the dimension stays the same.

## 5. Scale and efficiency

<img src="../results/plots/scaling.png" class="fig">
<p class="cap"><b>Figure 4.</b> Brute force vs HNSW as the corpus grows from 10k to 538k questions
(LSTM vectors, search only, log–log).</p>

**Every 10× more data costs brute force 10× in latency, and HNSW mostly build time.**
From 10k to 100k questions, brute-force search time grows 9.5× (0.56 → 5.3 ms) and reaches
27.4 ms at 538k: it is O(n), every row is scored. HNSW grows 3.0× over the same step and then
stays flat (0.59 → 0.61 ms from 100k to 538k), about O(log n), while it keeps **99.4–99.9%**
of the exact top-10. HNSW pays elsewhere: build time grows faster than n (0.3 s at 10k, 92 s
at 538k), and its memory is 27% above the raw vectors at every size (the graph links:
697 vs 551 MB at 538k); both grow 10× per 10× of data. Extrapolating the linear trend,
brute force alone would exceed the 50 ms budget near 1M questions, while HNSW would still
answer in about 1 ms. At 538k brute force still fits, so the index choice is about headroom
and cost, not feasibility.

## 6. Limitations and how to reproduce

- Frozen GloVe vectors and ≈120k training pairs favour the recurrent encoders; a pretrained
  Transformer (BERT-style) would likely invert the encoder ranking. The index settings were
  tuned on bow vectors on val. Seeds 1–2 were trained on a GPU and seed 0 on a CPU (same code,
  config and budget; GPU and CPU arithmetic are not bit-identical).
- Reproduce: `bash scripts/run_all.sh` (trains missing checkpoints, runs every Table 1 test),
  `python src/summarize.py` (Table 1), `python src/stress.py shuffle distances swap scaling curves`
  and `python src/plots.py` (Table 2, Figures 1–4), `python src/demo.py "<question>"` (live demo:
  top 5 from two encoders side by side). Live swap: `python src/run_eval.py --config
  configs/variants/index_hnsw.yaml --split test`.
