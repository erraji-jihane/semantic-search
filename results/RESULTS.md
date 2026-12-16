# results (test split, recall@10, latency = encode + search of one query)

## encoder

| encoder | recall@10 | seeds | median ms | p95 ms | vectors scored |
|---|---|---|---|---|---|
| lstm | 0.8577 ± 0.0009 | 3 | 37.3 | 42.0 | 537,931 |
| gru | 0.8569 ± 0.0005 | 3 | 36.2 | 39.7 | 537,931 |
| rnn | 0.8419 ± 0.0012 | 3 | 35.8 | 38.4 | 537,931 |
| transformer | 0.8226 ± 0.0027 | 3 | 36.6 | 39.8 | 537,931 |
| bow | 0.6764 | 1 | 28.3 | 29.6 | 537,931 |

## pooling (lstm)

| pooling | recall@10 | seeds | median ms | p95 ms | vectors scored |
|---|---|---|---|---|---|
| max | 0.8605 ± 0.0028 | 3 | 37.6 | 44.9 | 537,931 |
| mean | 0.8577 ± 0.0009 | 3 | 37.3 | 42.0 | 537,931 |
| last | 0.8292 ± 0.0030 | 3 | 38.5 | 43.2 | 537,931 |

## distance

| distance | recall@10 | seeds | median ms | p95 ms | vectors scored |
|---|---|---|---|---|---|
| lstm + cosine | 0.8577 ± 0.0009 | 3 | 37.3 | 42.0 | 537,931 |
| lstm + euclidean | 0.8047 ± 0.0014 | 3 | 37.5 | 42.0 | 537,931 |
| bow + euclidean | 0.6818 | 1 | 36.9 | 39.4 | 537,931 |
| bow + cosine | 0.6764 | 1 | 28.3 | 29.6 | 537,931 |
| lstm + dot | 0.2587 ± 0.0199 | 3 | 36.0 | 40.3 | 537,931 |
| bow + dot | 0.0170 | 1 | 35.5 | 36.7 | 537,931 |

## index (lstm, cosine)

| index | recall@10 | seeds | median ms | p95 ms | vectors scored |
|---|---|---|---|---|---|
| brute_force | 0.8577 ± 0.0009 | 3 | 37.3 | 42.0 | 537,931 |
| hnsw | 0.8538 ± 0.0012 | 3 | 2.3 | 5.0 | 1,988 |
| faiss_ivf | 0.8405 ± 0.0004 | 3 | 4.3 | 7.5 | 17,274 |
| lsh | 0.7093 ± 0.0025 | 3 | 5.6 | 8.3 | 3,085 |

## index (lstm, max pooling, cosine)

| index | recall@10 | seeds | median ms | p95 ms | vectors scored |
|---|---|---|---|---|---|
| brute_force | 0.8605 ± 0.0028 | 3 | 37.6 | 44.9 | 537,931 |
| hnsw | 0.8556 ± 0.0032 | 3 | 2.7 | 8.3 | 1,935 |
