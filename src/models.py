"""step 11: trainable sentence encoders (pytorch).

ids -> glove embedding (frozen by default) -> sequence encoder -> pooling -> [batch, dim]

rnn: h_t = tanh(W_x x_t + W_h h_(t-1) + b), same weights at every step

run from the repo root: python src/models.py   (hand checks)
"""

import math

import torch
import yaml
from torch import nn

from embeddings import load_embeddings
from paths import CONFIG

POOLINGS = ("last", "mean", "max")


def pool(states, lengths, name):
    """[b, t, d] token states -> [b, d]; positions >= length (padding) are ignored."""
    lengths = lengths.clamp(min=1)
    real = torch.arange(states.size(1), device=states.device)[None, :] < lengths[:, None]  # [b, t]
    if name == "last":
        return states[torch.arange(states.size(0)), lengths - 1]  # last real token
    if name == "mean":
        return (states * real[..., None]).sum(dim=1) / lengths[:, None]
    if name == "max":
        return states.masked_fill(~real[..., None], float("-inf")).max(dim=1).values
    raise ValueError(f"pooling must be one of {POOLINGS}, got {name!r}")


class SentenceEncoder(nn.Module):
    def __init__(self, table, name, dim, pooling, freeze=True):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.as_tensor(table), freeze=freeze, padding_idx=0)
        if name == "rnn":
            self.seq = nn.RNN(table.shape[1], dim, batch_first=True)
        else:
            raise NotImplementedError(f"encoder {name!r} not built yet; available: ['rnn']")
        self.pooling = pooling

    def forward(self, ids, lengths):
        """ids [b, t], lengths [b] -> sentence vectors [b, dim]."""
        # unidirectional: states before position `length` never see the padding after it
        states, _ = self.seq(self.embed(ids))  # [b, t, dim]
        return pool(states, lengths, self.pooling)


def main():
    # hand check 1: pooling, states [1,5] [3,-1] + pad [9,9], length 2
    states = torch.tensor([[[1.0, 5.0], [3.0, -1.0], [9.0, 9.0]]])
    for name, want in [("last", [3, -1]), ("mean", [2, 2]), ("max", [3, 5])]:
        assert torch.allclose(pool(states, torch.tensor([2]), name), torch.tensor([want], dtype=torch.float)), name

    # hand check 2: rnn, W_x = I, W_h = 0.5 I, b = 0
    rnn = nn.RNN(2, 2, batch_first=True)
    with torch.no_grad():
        rnn.weight_ih_l0.copy_(torch.eye(2))
        rnn.weight_hh_l0.copy_(0.5 * torch.eye(2))
        rnn.bias_ih_l0.zero_()
        rnn.bias_hh_l0.zero_()
    out, _ = rnn(torch.tensor([[[1.0, 0.0], [0.0, 1.0]]]))  # "learn python"
    h1 = math.tanh(1.0)  # 0.7616; kept exact: rounding it to 0.76 first gives 0.3627, not 0.3634
    want = torch.tensor([[h1, 0.0], [math.tanh(0.5 * h1), h1]])
    assert torch.allclose(out[0], want, atol=1e-6), out
    out_rev, _ = rnn(torch.tensor([[[0.0, 1.0], [1.0, 0.0]]]))  # "python learn"
    print(f"rnn h_2: learn python {out[0, 1].tolist()}  vs  python learn {out_rev[0, 1].tolist()}")
    print("hand checks: OK\n")

    # the real model, untrained: shapes and trainable weights
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    _, table = load_embeddings(cfg["tokenizer"])
    enc = cfg["encoder"]
    model = SentenceEncoder(table, "rnn", enc["dim"], cfg["pooling"]["name"], enc["freeze_embeddings"])
    n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
    assert n_train == 256 * 300 + 256 * 256 + 2 * 256, n_train  # 142,848 when frozen
    vecs = model(torch.randint(2, len(table), (4, 40)), torch.tensor([5, 12, 40, 1]))
    print(f"rnn model: 4 questions -> {tuple(vecs.shape)}, trainable weights {n_train:,}")


if __name__ == "__main__":
    main()
