#!/usr/bin/env python3
"""Text to image: MOSS-Image, its text encoder Qwen3.5-9B, the FLUX.2 image decoder and the tokenizer -> one GGUF.

  convert_moss.py MOSS.gguf QWEN3.5-9B.gguf VAE.safetensors TOKENIZER.json STEPS OUT.gguf

MOSS.gguf: what flito-quantize makes of merge_moss_lora.py's result. STEPS: 2 or 4, whichever LoRA went in.
Quantized matrices are copied as they are: Q3_K, Q4_K, Q5_K, Q6_K, Q8_0 and IQ4_XS are what src/quants.cuh
can read. The two blocks that refine the text, which flito-quantize leaves in F16, become Q8_0.
"""
import json, re, sys
import numpy as np
from gguf_file import F16, F32, gguf_layout, kv, read_safetensors, write_gguf

SIGMAS = {"2": "1.0 0.91", "4": "1.0 0.91 0.717 0.024"}
Q8_0 = 8
BYTES = {0: (1, 4), 1: (1, 2), 8: (32, 34), 11: (256, 110), 12: (256, 144), 13: (256, 176), 14: (256, 210), 23: (256, 136)} # per block of values


def tensors_of(path):
    info, start = gguf_layout(path)
    data = np.memmap(path, np.uint8, "r")
    for name, shape, kind, _, offset in info:
        while len(shape) > 1 and shape[0] == 1: # ggml writes four dimensions
            shape = shape[1:]
        assert kind in BYTES, f"{name}: type {kind} is not supported"
        size, n = BYTES[kind]
        raw = data[start + offset:start + offset + int(np.prod(shape)) // size * n]
        yield name, kind, raw.view({0: np.float32, 1: np.float16}.get(kind, np.uint8)), shape


def q8_0(x):
    x = np.asarray(x, np.float32).reshape(-1, 32)
    d = np.abs(x).max(1, keepdims=True) / 127
    q = np.rint(x / np.where(d, d, 1)).astype(np.int8)
    return np.concatenate([d.astype(np.float16).view(np.uint8), q.view(np.uint8)], 1).reshape(-1)


def natural(t):
    return [int(p) if p.isdigit() else p for p in re.split(r"(\d+)", t[0])]


def main():
    moss, qwen, vae, tokenizer, steps, out = sys.argv[1:]
    tensors = []
    for name, kind, x, shape in tensors_of(moss):
        name = name.removeprefix("model.diffusion_model.")
        if name == "rope.bands":
            continue
        name = "refine." + name.removeprefix("text_embedder.") if name.startswith("text_embedder.") else "moss." + name
        if name.startswith("refine.") and kind == F16:
            kind, x = Q8_0, q8_0(x)
        tensors.append((name, kind, x, shape))
    for name, kind, x, shape in tensors_of(qwen):
        if name == "output.weight":
            continue
        if name == "token_embd.weight":
            tensors.append(("vocab.embedding", kind, x, shape)) # host only
            continue
        tensors.append(("text." + name.replace("blk.", "blocks.").replace("post_attention_norm", "ffn_norm"), kind, x, shape))
    s = {k: v for k, v in read_safetensors(vae) if not k.startswith(("encoder.", "quant_conv."))}
    tensors.append(("vae.latent_std", F32, np.sqrt(s.pop("bn.running_var") + 1e-4), (128,)))
    tensors.append(("vae.latent_mean", F32, s.pop("bn.running_mean"), (128,)))
    for name, x in s.items():
        name = "vae." + name.removeprefix("decoder.")
        if x.ndim == 4: # [out][in][y][x] -> [out][y][x][in], for maps.cuh
            x = x.transpose(0, 2, 3, 1).reshape(x.shape[0], -1)
        tensors.append((name, F16 if x.ndim == 2 else F32, x, x.shape))
    t = json.load(open(tokenizer))
    vocab = t["model"]["vocab"]
    pieces = [None] * (max(max(vocab.values()), max(a["id"] for a in t["added_tokens"])) + 1)
    for k, i in vocab.items():
        pieces[i] = k
    for a in t["added_tokens"]:
        pieces[a["id"]] = a["content"]
    assert None not in pieces
    meta = [kv("general.architecture", "moss-image"), kv("general.license", "Apache 2.0"), kv("moss.sigmas", SIGMAS[steps]),
            kv("vocab.pieces", pieces), kv("vocab.merges", [" ".join(m) if isinstance(m, list) else m for m in t["model"]["merges"]])]
    write_gguf(out, meta, sorted(tensors, key=natural))


main()
