"""step 11: trainable sentence encoders (pytorch).

ids -> glove embedding (frozen by default) -> sequence encoder -> pooling -> [batch, dim]

rnn:  h_t = tanh(W_x x_t + W_h h_(t-1) + b), same weights at every step
lstm: gates f, i, o = sigmoid(...), candidate g = tanh(...), all of [h_(t-1), x_t];
      c_t = f * c_(t-1) + i * g   (cell state: additive path, gradient scaled only by f)
      h_t = o * tanh(c_t)
gru:  gates r, z = sigmoid(...); candidate n = tanh(W_n x_t + r * (U_n h_(t-1)) + b_n)
      h_t = (1 - z) * n + z * h_(t-1)   (pytorch convention: z = share of old memory kept)
transformer: linear 300 -> dim, + sinusoidal positions, then blocks of
      x = norm(x + multihead_attention(x));  x = norm(x + feedforward(x))
      attention = softmax(q k^T / sqrt(d_k)) v, padding keys masked to -inf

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


def sinusoidal_positions(max_len, d):
    """[max_len, d]: PE(pos, 2i) = sin(pos / 10000^(2i/d)), PE(pos, 2i+1) = cos(same)."""
    pos = torch.arange(max_len, dtype=torch.float)[:, None]
    angle = pos / 10000 ** (torch.arange(0, d, 2, dtype=torch.float) / d)
    pe = torch.zeros(max_len, d)
    pe[:, 0::2], pe[:, 1::2] = torch.sin(angle), torch.cos(angle)
    return pe


class TransformerSeq(nn.Module):
    """projection + positions + encoder blocks; no causal mask (every token sees every token)."""

    def __init__(self, in_dim, dim, max_len, layers, heads, ff_dim, dropout):
        super().__init__()
        self.proj = nn.Linear(in_dim, dim)  # 300 -> 256
        self.register_buffer("pe", sinusoidal_positions(max_len, dim))  # buffer: saved, not trained
        block = nn.TransformerEncoderLayer(dim, heads, ff_dim, dropout, batch_first=True)
        self.blocks = nn.TransformerEncoder(block, layers, enable_nested_tensor=False)

    def forward(self, x, pad):
        """x [b, t, in_dim], pad [b, t] True at padding -> states [b, t, dim]."""
        x = self.proj(x) + self.pe[: x.size(1)]
        return self.blocks(x, src_key_padding_mask=pad)


class SentenceEncoder(nn.Module):
    def __init__(self, table, name, dim, pooling, freeze=True, max_len=40, transformer=None):
        super().__init__()
        self.embed = nn.Embedding.from_pretrained(torch.as_tensor(table), freeze=freeze, padding_idx=0)
        in_dim = table.shape[1]
        if name == "rnn":
            self.seq = nn.RNN(in_dim, dim, batch_first=True)
        elif name == "lstm":
            self.seq = nn.LSTM(in_dim, dim, batch_first=True)  # returns (states, (h_n, c_n))
        elif name == "gru":
            self.seq = nn.GRU(in_dim, dim, batch_first=True)
        elif name == "transformer":
            self.seq = TransformerSeq(in_dim, dim, max_len, **transformer)
        else:
            raise NotImplementedError(f"unknown encoder {name!r}; available: rnn, lstm, gru, transformer")
        self.name, self.pooling = name, pooling

    def forward(self, ids, lengths):
        """ids [b, t], lengths [b] -> sentence vectors [b, dim]."""
        x = self.embed(ids)
        if self.name == "transformer":
            pad = torch.arange(ids.size(1), device=ids.device)[None, :] >= lengths.clamp(min=1)[:, None]
            states = self.seq(x, pad)  # padding masked inside attention
        else:
            # unidirectional: states before position `length` never see the padding after it
            states, _ = self.seq(x)
        return pool(states, lengths, self.pooling)  # [b, dim]


def build_model(cfg, table):
    """the one place a model is built from the config (train.py and run_eval.py both use it)."""
    enc = cfg["encoder"]
    return SentenceEncoder(table, enc["name"], enc["dim"], cfg["pooling"]["name"], enc["freeze_embeddings"],
                           cfg["tokenizer"]["max_len"], cfg.get("transformer"))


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

    # hand check 3: lstm, 1-d; recurrent weights 0; forget bias 2, input / candidate weight 1
    lstm = nn.LSTM(1, 1, batch_first=True)
    with torch.no_grad():  # pytorch stacks the 4 parts in the order i, f, g, o
        lstm.weight_ih_l0.copy_(torch.tensor([[1.0], [0.0], [1.0], [0.0]]))
        lstm.weight_hh_l0.zero_()
        lstm.bias_ih_l0.copy_(torch.tensor([0.0, 2.0, 0.0, 0.0]))
        lstm.bias_hh_l0.zero_()
    out, _ = lstm(torch.tensor([[[1.0], [0.0]]]))  # x_1 = 1, x_2 = 0
    sig = lambda z: 1 / (1 + math.exp(-z))
    c1 = sig(2) * 0 + sig(1) * math.tanh(1)  # 0.8808 * 0 + 0.7311 * 0.7616 = 0.5568
    c2 = sig(2) * c1 + sig(0) * math.tanh(0)  # 0.8808 * 0.5568 + 0 = 0.4904
    want = torch.tensor([[0.5 * math.tanh(c1)], [0.5 * math.tanh(c2)]])  # h = o * tanh(c), o = 0.5
    assert torch.allclose(out[0], want, atol=1e-6), out
    print(f"lstm: c_1 {c1:.4f}  h_1 {out[0, 0, 0]:.4f}   c_2 {c2:.4f}  h_2 {out[0, 1, 0]:.4f}")

    # hand check 4: gru, 1-d; gate weights 0 -> r = z = 0.5; candidate n = tanh(x + r * h)
    gru = nn.GRU(1, 1, batch_first=True)
    with torch.no_grad():  # pytorch stacks the 3 parts in the order r, z, n
        gru.weight_ih_l0.copy_(torch.tensor([[0.0], [0.0], [1.0]]))
        gru.weight_hh_l0.copy_(torch.tensor([[0.0], [0.0], [1.0]]))
        gru.bias_ih_l0.zero_()
        gru.bias_hh_l0.zero_()
    out, _ = gru(torch.tensor([[[1.0], [0.0]]]))  # x_1 = 1, x_2 = 0
    h1 = 0.5 * math.tanh(1.0) + 0.5 * 0.0  # (1 - z) n_1 + z h_0 = 0.3808
    h2 = 0.5 * math.tanh(0.0 + 0.5 * h1) + 0.5 * h1  # 0.5 * 0.1881 + 0.5 * 0.3808 = 0.2845
    assert torch.allclose(out[0], torch.tensor([[h1], [h2]]), atol=1e-6), out
    print(f"gru:  h_1 {out[0, 0, 0]:.4f}   h_2 {out[0, 1, 0]:.4f}")

    # hand check 5: attention, W_Q = W_K = W_V = W_O = I, d_k = 2, x = [1,0] [0,1] [1,1]
    attn = nn.MultiheadAttention(2, 1, bias=False, batch_first=True)
    with torch.no_grad():
        attn.in_proj_weight.copy_(torch.cat([torch.eye(2)] * 3))  # W_Q, W_K, W_V stacked
        attn.out_proj.weight.copy_(torch.eye(2))
    x = torch.tensor([[[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]])
    out, w = attn(x, x, x)
    e = math.exp(1 / math.sqrt(2))  # e^0.7071 = 2.0281
    w1 = [e / (2 * e + 1), 1 / (2 * e + 1), e / (2 * e + 1)]  # row 1: [0.4011, 0.1978, 0.4011]
    assert torch.allclose(w[0, 0], torch.tensor(w1), atol=1e-4), w
    assert torch.allclose(out[0, 0], torch.tensor([w1[0] + w1[2], w1[1] + w1[2]]), atol=1e-4), out
    assert torch.allclose(out[0, 2], torch.tensor([0.7518, 0.7518]), atol=1e-4), out
    print(f"attention: weights row 1 {[round(v, 4) for v in w[0, 0].tolist()]}, "
          f"out 'learn' {[round(v, 4) for v in out[0, 0].tolist()]}, out 'fast' {[round(v, 4) for v in out[0, 2].tolist()]}")

    # hand check 6: padding mask, token 3 masked -> its weight is 0
    _, w = attn(x, x, x, key_padding_mask=torch.tensor([[False, False, True]]))
    assert torch.allclose(w[0, 0], torch.tensor([e / (e + 1), 1 / (e + 1), 0.0]), atol=1e-4), w  # [0.6698, 0.3302, 0]
    print(f"padding mask: weights row 1 {[round(v, 4) for v in w[0, 0].tolist()]}")

    # hand check 7: positions, pos 1 -> [sin(1), cos(1), ...]
    pe = sinusoidal_positions(40, 256)
    assert torch.allclose(pe[1, :2], torch.tensor([math.sin(1), math.cos(1)])), pe[1, :2]
    print(f"positional encoding pos 1, dims 0-1: {[round(v, 4) for v in pe[1, :2].tolist()]}")
    print("hand checks: OK\n")

    # the real models, untrained: shapes and trainable weights (glove frozen)
    with open(CONFIG) as f:
        cfg = yaml.safe_load(f)
    _, table = load_embeddings(cfg["tokenizer"])
    one_part = 256 * 300 + 256 * 256 + 2 * 256  # 142,848: one rnn, or one lstm / gru part
    block = 4 * (256 * 256 + 256) + (256 * 512 + 512 + 512 * 256 + 256) + 2 * (256 + 256)  # 527,104
    expected = {"rnn": one_part, "lstm": 4 * one_part, "gru": 3 * one_part,
                "transformer": (300 * 256 + 256) + 2 * block}  # 1,131,264
    for name, want in expected.items():
        model = build_model({**cfg, "encoder": {**cfg["encoder"], "name": name}}, table)
        n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert n_train == want, (name, n_train)
        vecs = model(torch.randint(2, len(table), (4, 40)), torch.tensor([5, 12, 40, 1]))
        print(f"{name} model: 4 questions -> {tuple(vecs.shape)}, trainable weights {n_train:,}")


if __name__ == "__main__":
    main()
