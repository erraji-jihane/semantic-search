"""step 11: train the encoders with in-batch negatives.

piece 1: training data = the duplicate pairs of one split as fixed-length
id tensors. only label-1 pairs are used: with in-batch negatives the wrong
answers come from the other pairs in the same batch, not from label-0 pairs.
piece 3: the loss. cosine of every a vs every b, / temperature, softmax per
row; cross-entropy wants pair i's partner (the diagonal) to win. symmetric:
rows (a finds b) and columns (b finds a), averaged.
piece 4: the loop. adam on shuffled batches, gradient clipping, val loss
after every epoch, stop at the epoch count or the time budget. the weights
of the epoch with the lowest val loss are saved (early stopping on val).

run from the repo root:
    python src/train.py --encoder rnn                    full training, saves a checkpoint
    python src/train.py --encoder rnn --max-batches 20   quick test: speed check, saves nothing
    python src/train.py --encoder lstm --pooling max     other pooling, own checkpoint
"""

import argparse
import math
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from config import load_config
from embeddings import load_embeddings
from encoders import encode_texts
from models import POOLINGS, build_model
from paths import CHECKPOINTS, SPLIT_TSV

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")  # gpu if there is one


def load_pairs(split, vocab, tok_cfg):
    """duplicate pairs of `split` -> dict of int64 tensors ids_a, len_a, ids_b, len_b."""
    df = pd.read_csv(SPLIT_TSV, sep="\t", keep_default_na=False)
    dups = df[(df["split"] == split) & (df["is_duplicate"] == 1) & (df["qid1"] != df["qid2"])]
    ids_a, len_a = encode_texts(dups["question1"].tolist(), vocab, tok_cfg)
    ids_b, len_b = encode_texts(dups["question2"].tolist(), vocab, tok_cfg)
    arrays = {"ids_a": ids_a, "len_a": len_a, "ids_b": ids_b, "len_b": len_b}
    return {name: torch.from_numpy(arr).long() for name, arr in arrays.items()}


def in_batch_loss(vec_a, vec_b, temperature):
    """symmetric in-batch negatives: [n, d] x [n, d] -> scalar loss."""
    a, b = F.normalize(vec_a, dim=1), F.normalize(vec_b, dim=1)
    logits = a @ b.T / temperature  # [n, n]: cosine of every a vs every b
    target = torch.arange(len(a), device=a.device)  # pair i's partner sits on the diagonal
    return (F.cross_entropy(logits, target) + F.cross_entropy(logits.T, target)) / 2


def set_seed(seed):
    """same seed -> same initial weights and same batch order."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def batches(pairs, batch_size, generator=None):
    """yield batches of pairs; shuffled if a generator is given, else in fixed order.

    the last partial batch is dropped, so every step has batch_size - 1 negatives.
    """
    n = len(pairs["ids_a"])
    order = torch.randperm(n, generator=generator) if generator is not None else torch.arange(n)
    for start in range(0, n - batch_size + 1, batch_size):
        idx = order[start:start + batch_size]
        yield {name: tensor[idx] for name, tensor in pairs.items()}


def batch_loss(model, batch, temperature):
    batch = {name: t.to(DEVICE) for name, t in batch.items()}  # no-op on cpu
    vec_a = model(batch["ids_a"], batch["len_a"])
    vec_b = model(batch["ids_b"], batch["len_b"])
    return in_batch_loss(vec_a, vec_b, temperature)


def val_loss(model, pairs, batch_size, temperature):
    """mean loss over val pairs in fixed order (same batches every epoch), no learning."""
    model.eval()
    with torch.no_grad():
        losses = [batch_loss(model, b, temperature).item() for b in batches(pairs, batch_size)]
    model.train()
    return sum(losses) / len(losses)


def checkpoint_path(cfg):
    return CHECKPOINTS / f"{cfg['encoder']['name']}_{cfg['pooling']['name']}_seed{cfg['seed']}.pt"


def train(cfg, max_batches=None):
    tr, enc = cfg["train"], cfg["encoder"]
    if tr["loss"] != "in_batch":
        raise NotImplementedError(f"loss {tr['loss']!r} not built; available: ['in_batch']")
    set_seed(cfg["seed"])

    vocab, table = load_embeddings(cfg["tokenizer"])
    model = build_model(cfg, table).to(DEVICE)
    trainable = [p for p in model.parameters() if p.requires_grad]  # frozen glove excluded
    optimizer = torch.optim.Adam(trainable, lr=tr["lr"])
    train_pairs = load_pairs("train", vocab, cfg["tokenizer"])
    val_pairs = load_pairs("val", vocab, cfg["tokenizer"])
    generator = torch.Generator().manual_seed(cfg["seed"])
    n_batches = len(train_pairs["ids_a"]) // tr["batch_size"]
    budget_s = tr["max_gpu_hours"] * 3600

    print(f"training {enc['name']} + {cfg['pooling']['name']} pooling, seed {cfg['seed']}: "
          f"{sum(p.numel() for p in trainable):,} trainable weights, {n_batches} batches per epoch, on {DEVICE}")
    print(f"val loss before training: {val_loss(model, val_pairs, tr['batch_size'], tr['temperature']):.4f}")

    start = time.perf_counter()
    best = {"val": float("inf"), "epoch": 0, "state": None}
    for epoch in range(1, tr["epochs"] + 1):
        losses = []
        for step, batch in enumerate(batches(train_pairs, tr["batch_size"], generator), 1):
            loss = batch_loss(model, batch, tr["temperature"])
            optimizer.zero_grad()
            loss.backward()  # backprop: d loss / d every trainable weight
            torch.nn.utils.clip_grad_norm_(trainable, tr["grad_clip"])
            optimizer.step()
            losses.append(loss.item())
            if step % 50 == 0 or step == max_batches:
                per_batch = (time.perf_counter() - start) / ((epoch - 1) * n_batches + step)
                print(f"  epoch {epoch} batch {step}/{n_batches}: loss {loss.item():.4f}  "
                      f"({per_batch:.2f} s/batch, ~{per_batch * n_batches / 60:.0f} min/epoch)")
            if step == max_batches:
                break
        vl = val_loss(model, val_pairs, tr["batch_size"], tr["temperature"])
        elapsed = time.perf_counter() - start
        print(f"epoch {epoch}: train loss {sum(losses) / len(losses):.4f}  val loss {vl:.4f}  "
              f"({elapsed / 60:.1f} min)")
        if max_batches:
            print("test run: stopping after one short epoch, nothing saved")
            return model
        if vl < best["val"]:  # copy: the live weights keep changing in later epochs
            best = {"val": vl, "epoch": epoch,
                    "state": {name: t.detach().cpu().clone() for name, t in model.state_dict().items()}}
        if elapsed > budget_s:
            print(f"time budget of {tr['max_gpu_hours']} h reached, stopping")
            break

    CHECKPOINTS.mkdir(exist_ok=True)
    path = checkpoint_path(cfg)
    torch.save({"config": cfg, "state_dict": best["state"], "epoch": best["epoch"],
                "val_loss": best["val"]}, path)
    print(f"saved {path} (best val loss {best['val']:.4f} at epoch {best['epoch']})")
    model.load_state_dict(best["state"])
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", help="variant file over base.yaml, e.g. configs/variants/encoder_gru.yaml")
    parser.add_argument("--encoder", help="override encoder.name from the config, e.g. rnn")
    parser.add_argument("--pooling", choices=POOLINGS, help="override pooling.name from the config")
    parser.add_argument("--seed", type=int, help="override seed: initial weights + batch order")
    parser.add_argument("--max-batches", type=int, help="quick test: train only this many batches")
    args = parser.parse_args()

    # hand checks, t = 0.25 (cosines become 0 or 4), 3 orthogonal unit vectors
    eye = torch.eye(3)
    good = in_batch_loss(eye, eye, 0.25)  # each partner = itself: diagonal 4, rest 0
    assert math.isclose(good.item(), -math.log(math.e ** 4 / (math.e ** 4 + 2)), rel_tol=1e-5)
    bad = in_batch_loss(eye, eye.roll(1, dims=0), 0.25)  # every partner wrong: diagonal 0
    assert math.isclose(bad.item(), -math.log(1 / (math.e ** 4 + 2)), rel_tol=1e-5)
    print(f"hand check loss: right pairs {good.item():.4f}, wrong pairs {bad.item():.4f}: OK\n")

    cfg = load_config(args.config)  # base.yaml, plus one variant file if given
    if args.encoder:
        cfg["encoder"]["name"] = args.encoder
    if args.pooling:
        cfg["pooling"]["name"] = args.pooling
    if args.seed is not None:
        cfg["seed"] = args.seed
    if cfg["encoder"]["name"] == "bow":
        raise SystemExit("bow has no weights to train; pass --encoder rnn (or set encoder.name)")
    train(cfg, args.max_batches)


if __name__ == "__main__":
    main()
