# Handoff: where the project stands (2026-12-16, ~04:00)

> **Update 05:40: finished on the GPU PC.** All test runs are done (3 seeds for every
> trained variant, all evaluated on the GTX 1660 Ti PC), `results/RESULTS.md` is built and
> section 5.2 of `report/REPORT.md` is filled; the abstract now quotes test numbers.
> Notes: `src/train.py` needed a one-line fix to run on a GPU (loss target device). The
> disk filled up once (each model's cached corpus vectors are ~550 MB in `cache/vectors/`,
> safe to delete after its evals); the failed steps were re-run. The steps below are kept
> for reference only.

Read this first when continuing on another machine or in a new Claude session.

## Deadline and goal

- Everything (final runs, results tables, report) must be ready by **10:00 on 2026-12-16**.
  The exam is on Dec 19/20.
- The project is finished except for the **final test runs**, the **tables** and filling
  the **test section of `report/REPORT.md`** (marked "TO FILL").

## Working style the user asked for

- Pick the sensible option and keep going, then report what was done. Don't stop to ask
  for routine steps (code, runs, commits, pushes to this private repo). Do ask before
  anything destructive.
- Work one logical piece at a time, explain it in plain English, and ask 2 check
  questions as a study aid. Commit each piece.
- Code comments are short, lowercase and technical. Teaching stays in the chat. Keep the
  user's own comments in `src/download_data.py` word for word.
- The user is preparing for an ANN exam: explain the theory with small examples that can
  be computed by hand.

## Done

- Data → clean → leakage-free split → evaluation (recall@10 + latency) → tokenizer →
  GloVe table.
- Encoders bow / rnn / lstm / gru / transformer, poolings last / mean / max, distances
  cosine / dot / euclidean, indexes brute_force / lsh / faiss_ivf / hnsw. Each part is
  swappable from `configs/base.yaml` or a command-line flag.
- Seed 0 is trained for rnn, lstm, gru, transformer (mean pooling) and for lstm with last
  and max pooling. The checkpoints come in the zip, not in git.
- Index settings were tuned on val (in the config). `run_eval` caches corpus vectors in
  `cache/vectors/`.
- `scripts/run_all.sh` runs every final test evaluation and trains the missing seeds 1
  and 2. `src/summarize.py` builds `results/RESULTS.md`.
- The report draft is in `report/REPORT.md`.

## Results so far

- Val numbers are in `report/REPORT.md`, section 5.1.
- Test runs made on the laptop CPU are in `results/runs.jsonl`; each row records its
  `device`.
- Test recall@10 for seed 0: lstm 0.8577, gru 0.8564, rnn 0.8431, transformer 0.8205,
  bow 0.6763, lstm+dot 0.2794, bow+dot 0.0169.

## Continue on the GPU PC

1. Install **Python 3.14** and **Git for Windows** (it provides `bash`).
2. Get the code:
   ```
   git clone https://github.com/erraji-jihane/semantic-search.git
   cd semantic-search
   ```
3. Install packages. First check the CUDA version with `nvidia-smi`, then:
   ```
   pip install torch --index-url https://download.pytorch.org/whl/cu128
   pip install numpy pandas pyyaml faiss-cpu
   python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_name(0))"
   ```
   The last line must print `True` and the GPU name.
4. Download the data and the trained models (not in git, 430 MB) from the GitHub release,
   and unzip them into the repo root:
   ```
   gh release download handoff-2026-12-16 -p semantic-search-files.zip
   unzip semantic-search-files.zip
   ```
   Without `gh`: open the repo on github.com → Releases → `handoff-2026-12-16` → download
   `semantic-search-files.zip`, then unzip it in the repo folder. It holds
   `data/processed/pairs_split.tsv`, `cache/vocab.json`, `cache/embeddings.npy` and
   `checkpoints/*.pt`. Check: `ls checkpoints` shows 6 `.pt` files.
5. Quick test: `python src/train.py --encoder lstm --max-batches 20` must say `on cuda`.
6. **Take over from the laptop.** The laptop keeps training and pushes as it goes: results
   to `results/runs.jsonl` (in git), and every newly trained model as a separate `.pt` file
   in the same release. So, right before starting:
   - tell the laptop session to **stop** (or close it), so the two machines don't both push;
   - get its latest state:
     ```
     git pull
     gh release download handoff-2026-12-16 -p "*.pt" -D checkpoints --skip-existing
     ```
   - run everything:
     ```
     bash scripts/run_all.sh 09:45
     ```
   `run_all.sh` skips every model that already has a checkpoint and trains only the
   missing seeds. It re-runs every evaluation, so all final latencies come from the GPU PC.
   `summarize.py` keeps the latest row of each variant, so the GPU rows replace the laptop
   rows, and the laptop rows remain as a fallback if a GPU run fails.
7. When it finishes: check `results/RESULTS.md`, fill section 5.2 of the report, update the
   abstract if a conclusion changed, then commit and push.

Until the takeover, the laptop keeps running its own `run_all.sh` and pushing its progress.
