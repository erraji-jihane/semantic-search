#!/usr/bin/env bash
# every final run, one after another (nothing competes for the cpu, so latency is fair).
# training is skipped when its checkpoint exists; each eval appends to results/runs.jsonl.
# final numbers are on the test split; choices were made on val.
# a training only starts if its rough duration still fits before DEADLINE (hh:mm today);
# skipped seeds are simply missing from the tables (seed counts are shown there).
# run from the repo root: bash scripts/run_all.sh [deadline hh:mm, default 09:45]

set -u
mkdir -p logs
DEADLINE=$(date -d "${1:-09:45}" +%s)
declare -A MINUTES=([rnn]=25 [lstm]=40 [gru]=40 [transformer]=95)  # train + eval on this laptop

fits() {  # encoder -> true if it can still finish before the deadline
    [ $(( $(date +%s) + ${MINUTES[$1]} * 60 )) -le "$DEADLINE" ]
}

train() {  # encoder pooling seed
    if [ -f "checkpoints/$1_$2_seed$3.pt" ]; then echo "skip train $1 $2 seed $3 (checkpoint exists)"; return; fi
    if ! fits "$1"; then echo "skip train $1 $2 seed $3 (would end after the deadline)"; return; fi
    echo "train $1 $2 seed $3  $(date +%H:%M)"
    python -u src/train.py --encoder "$1" --pooling "$2" --seed "$3" > "logs/train_$1_$2_seed$3.log" 2>&1 \
        || echo "FAILED train $1 $2 seed $3"
}

ev() {  # encoder pooling seed distance index
    if [ "$1" != bow ] && [ ! -f "checkpoints/$1_$2_seed$3.pt" ]; then return; fi
    echo "eval  $1 $2 seed $3 $4 $5  $(date +%H:%M)"
    python -u src/run_eval.py --encoder "$1" --pooling "$2" --seed "$3" --distance "$4" --index "$5" \
        --split test > "logs/eval_$1_$2_seed$3_$4_$5.log" 2>&1 || echo "FAILED eval $1 $2 seed $3 $4 $5"
}

# 1. seed 0, already trained: encoders, then the other distances, indexes and poolings
ev bow mean 0 cosine brute_force
for e in rnn lstm gru transformer; do ev $e mean 0 cosine brute_force; done
for d in dot euclidean; do ev bow mean 0 $d brute_force; ev lstm mean 0 $d brute_force; done
for i in lsh faiss_ivf hnsw; do ev lstm mean 0 cosine $i; done
for p in last max; do ev lstm $p 0 cosine brute_force; done

# 2. seeds 1 and 2 of the recurrent encoders (mean pooling), same evals as seed 0
for s in 1 2; do
    for e in rnn lstm gru; do train $e mean $s; ev $e mean $s cosine brute_force; done
    for d in dot euclidean; do ev lstm mean $s $d brute_force; done
    for i in lsh faiss_ivf hnsw; do ev lstm mean $s cosine $i; done
done

# 3. transformer seeds 1 and 2: the most expensive, so last
for s in 1 2; do train transformer mean $s; ev transformer mean $s cosine brute_force; done

# 4. seeds 1 and 2 of the other poolings, only if time is left
for s in 1 2; do
    for p in last max; do train lstm $p $s; ev lstm $p $s cosine brute_force; done
done

python src/summarize.py > logs/summarize.log 2>&1 || echo "FAILED summarize"
echo "all done  $(date +%H:%M)"
