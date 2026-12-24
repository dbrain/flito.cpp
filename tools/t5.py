"""flan-t5-base's tokenizer and encoder in numpy, for a few short texts."""
import struct
import numpy as np


def fields(b):
    """(number, value) of a protobuf message; length-delimited values stay bytes."""
    at = 0

    def varint():
        nonlocal at
        v = shift = 0
        while True:
            c = b[at]
            at += 1
            v |= (c & 127) << shift
            shift += 7
            if c < 128:
                return v
    while at < len(b):
        tag = varint()
        kind = tag & 7
        if kind == 0:
            v = varint()
        else:
            n = varint() if kind == 2 else {1: 8, 5: 4}[kind]
            v = b[at:at + n]
            at += n
        yield tag >> 3, v


def read_pieces(path):
    """The sentencepiece vocabulary: pieces, scores, and which of them text can turn into."""
    pieces, scores, usable = [], [], []
    for number, value in fields(open(path, "rb").read()):
        if number != 1:
            continue
        p = dict(fields(value))
        pieces.append(p[1].decode())
        scores.append(struct.unpack("<f", p[2])[0] if 2 in p else 0.0)
        usable.append(p.get(3, 1) not in (2, 3, 5)) # unknown, control, unused
    return pieces, np.array(scores, np.float32), np.array(usable)


def tokenize(text, pieces, scores, usable):
    """The split of highest score, then the end token. Plain ASCII only: nothing is normalized."""
    ids = {p: i for i, p in enumerate(pieces) if usable[i]}
    text = "\u2581" + text.replace(" ", "\u2581")
    best = [(0.0, None, None)] + [(-1e30, None, None)] * len(text)
    for end in range(1, len(text) + 1):
        for start in range(max(0, end - 32), end):
            i = ids.get(text[start:end])
            if i is not None and best[start][0] + scores[i] > best[end][0]:
                best[end] = (best[start][0] + float(scores[i]), start, i)
    out, at = [1], len(text)
    while at:
        assert best[at][2] is not None, f"cannot tokenize {text}"
        out.append(best[at][2])
        at = best[at][1]
    return out[::-1]


def encode(s, layers, tokens, heads=12):
    """Last hidden state, [tokens][768]."""
    x = s["shared.weight"][tokens].astype(np.float32)
    n = len(tokens)
    distance = np.arange(n)[None] - np.arange(n)[:, None]
    far = np.abs(distance)
    bucket = np.where(far < 8, far, np.minimum(15, 8 + (np.log(np.maximum(far, 1) / 8) / np.log(16) * 8).astype(int))) + 16 * (distance > 0)
    bias = s["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"][bucket].transpose(2, 0, 1)
    norm = lambda v, w: v / np.sqrt((v * v).mean(-1, keepdims=True) + 1e-6) * w
    gelu = lambda v: 0.5 * v * (1 + np.tanh(np.sqrt(2 / np.pi) * (v + 0.044715 * v ** 3)))
    for b in range(layers):
        p = f"encoder.block.{b}.layer."
        w = lambda name: s[p + name + ".weight"]
        h = norm(x, w("0.layer_norm"))
        q, k, v = ((h @ w(f"0.SelfAttention.{c}").T).reshape(n, heads, -1).transpose(1, 0, 2) for c in "qkv")
        a = q @ k.transpose(0, 2, 1) + bias # T5 does not scale it
        a = np.exp(a - a.max(-1, keepdims=True))
        x = x + (a / a.sum(-1, keepdims=True) @ v).transpose(1, 0, 2).reshape(n, -1) @ w("0.SelfAttention.o").T
        h = norm(x, w("1.layer_norm"))
        x = x + (gelu(h @ w("1.DenseReluDense.wi_0").T) * (h @ w("1.DenseReluDense.wi_1").T)) @ w("1.DenseReluDense.wo").T
    return norm(x, s["encoder.final_layer_norm.weight"])
