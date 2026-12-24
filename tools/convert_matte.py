#!/usr/bin/env python3
"""RMBG-2.0, as converted by vision.cpp, or BEN3 -> GGUF for src/rmbg.cu or src/ben3.cu. Needs only numpy.

  convert_matte.py RMBG-2.0-F16.gguf|ben3.safetensors OUT.gguf

RMBG's encoder blocks become pairs of steps, attention and MLP, so that streaming them needs less memory at a time. Convolutions
are stored as [out][y][x][in]: one matrix row per output channel, over a window of pixels. Batch norms are folded in.
"""
import re, sys
import numpy as np
from gguf_file import F16, F32, kv, read_gguf, read_safetensors, write_gguf

DEPTHS = [2, 2, 18, 2]


def fold(w):
    """The names ben3() asks for. The head's batch norms become part of the convolutions before them."""
    r = {}
    for k, x in w.items():
        if ".bn" in k:
            continue
        for a, b in (("encoder.embeddings.", "embeddings."), ("seg_head.", "head."), ("patch_embeddings.", "patch_embeddings.projection."), ("attention.o_proj", "attention.output.dense"),
                     ("mlp.up_proj", "mlp.fc1"), ("mlp.down_proj", "mlp.fc2"), ("classifier_head.2", "classifier_head.fc1"), ("classifier_head.4", "classifier_head.fc2")):
            k = k.replace(a, b)
        r[re.sub(r"attention\.([qkv])_proj", lambda m: "attention." + {"q": "query", "k": "key", "v": "value"}[m[1]], k)] = x
    for k in [k for k in w if k.endswith("running_var")]:
        n = k[:-len("running_var")]
        scale = w[n + "weight"] / np.sqrt(w[k] + 1e-5)
        c = "head." + n[len("seg_head."):].replace("bn", "conv")
        r[c + "weight"] = r[c + "weight"] * scale[:, None, None, None]
        r[c + "bias"] = (r[c + "bias"] - w[n + "running_mean"]) * scale + w[n + "bias"]
    return r


def ben3(w, path):
    out = []

    def put(name, x):
        out.append((name, F16 if x.ndim == 2 else F32, x, x.shape))

    def layer(to, name, x=None):
        put(to + ".weight", w[name + ".weight"] if x is None else x)
        if name + ".bias" in w:
            put(to + ".bias", w[name + ".bias"])

    def conv(to, name):
        x = w[name + ".weight"].transpose(0, 2, 3, 1)
        layer(to, name, x.reshape(len(x), -1))

    def transposed(to, name): # a row per output channel and place in the kernel, [y][x][out]
        x = w[name + ".weight"]
        layer(to, name, x.transpose(2, 3, 1, 0).reshape(-1, len(x)))

    layer("vit.patch", "embeddings.patch_embeddings.projection", w["embeddings.patch_embeddings.projection.weight"].reshape(768, 768))
    put("vit.extra", np.concatenate([w[f"embeddings.{n}"].reshape(-1, 768) for n in ("cls_token", "register_tokens")]).reshape(-1))
    for b in range(11): # the head does not read what the last block makes
        a, p = f"vit.blocks.{b}", f"encoder.layer.{b}"
        for to, name in dict(norm1="norm1", norm2="norm2", q="attention.query", k="attention.key", v="attention.value", out="attention.output.dense").items():
            layer(f"{a}.{to}", f"{p}.{name}")
        for i in (1, 2):
            layer(f"{a}.mlp.fc{i}", f"{p}.mlp.fc{i}")
            put(f"{a}.scale{i}", w[f"{p}.layer_scale{i}.lambda1"])
    for i in range(4):
        layer(f"dpt.project{i}", f"head.projects.{i}", w[f"head.projects.{i}.weight"].reshape(-1, 768))
        conv(f"dpt.enter{i}", f"head.scratch.layer{i + 1}_rn")
        f = f"head.scratch.refinenet{i + 1}"
        for to, unit in (("in", 1), ("out", 2)):
            for c in (1, 2):
                if i < 3 or unit == 2:
                    conv(f"dpt.fuse{i}.{to}.conv{c}", f"{f}.resConfUnit{unit}.conv{c}")
        conv(f"dpt.fuse{i}.last", f"{f}.out_conv")
    transposed("dpt.enlarge0", "head.resize_layers.0")
    transposed("dpt.enlarge1", "head.resize_layers.1")
    conv("dpt.shrink3", "head.resize_layers.3")
    conv("dpt.narrow", "head.mask_head.output_conv1")
    transposed("dpt.double", "head.mask_head.upsample_2x.0")
    conv("dpt.smooth", "head.mask_head.upsample_2x.2")
    for i in range(3):
        conv(f"dpt.mask{i}.conv1", f"head.mask_head.mask_heads.{i}.0")
        conv(f"dpt.mask{i}.conv2", f"head.mask_head.mask_heads.{i}.2")
    for i in (1, 2):
        layer(f"dpt.choose{i}", f"head.classifier_head.fc{i}")
    order = lambda t: (t[0].split(".")[:2], int(t[0].split(".")[2]) if ".blocks." in t[0] else -1, t[0])
    write_gguf(path, [kv("general.architecture", "ben3")], sorted(out, key=order))


def rmbg(w, path):
    out = []

    def put(name, x):
        out.append((f"matte.{name}" if not name.startswith("swin") else name, F16 if x.ndim == 2 else F32, x, x.shape))

    def linear(to, name, bias=True):
        put(to + ".weight", w[name + ".weight"])
        if bias:
            put(to + ".bias", w[name + ".bias"])

    def conv(to, name, scale=None, bias=None):
        x = w[name + ".weight"].transpose(0, 2, 3, 1)
        x = x.reshape(len(x), -1)
        put(to + ".weight", x if scale is None else x * scale[:, None])
        put(to + ".bias", w[name + ".bias"] if bias is None else bias)

    # the patch embedding is stored as [out][y][x][in] already
    x = w["bb.patch_embed.proj.weight"]
    assert x.shape == (192, 4, 4, 3), x.shape
    put("swin.patch.weight", x.reshape(192, 48))
    put("swin.patch.bias", w["bb.patch_embed.proj.bias"])
    linear("swin.patch_norm", "bb.patch_embed.norm")
    step = 0
    for layer, depth in enumerate(DEPTHS):
        linear(f"swin.out_norm.{layer}", f"bb.norm{layer}")
        for b in range(depth):
            a, p = f"swin.blocks.{step}", f"bb.layers.{layer}.blocks.{b}"
            if layer and not b:
                linear(f"{a}.merge_norm", f"bb.layers.{layer - 1}.downsample.norm")
                linear(f"{a}.merge", f"bb.layers.{layer - 1}.downsample.reduction", bias=False)
            linear(f"{a}.norm", f"{p}.norm1")
            linear(f"{a}.qkv", f"{p}.attn.qkv")
            linear(f"{a}.proj", f"{p}.attn.proj")
            out.append((f"{a}.near", F32, w[f"{p}.attn.relative_position_bias_table"].T, w[f"{p}.attn.relative_position_bias_table"].T.shape))
            m = f"swin.blocks.{step + 1}"
            linear(f"{m}.norm", f"{p}.norm2")
            linear(f"{m}.fc1", f"{p}.mlp.fc1")
            linear(f"{m}.fc2", f"{p}.mlp.fc2")
            step += 2

    def block(to, name):
        conv(f"{to}.conv_in", f"{name}.conv_in")
        conv(f"{to}.conv_out", f"{name}.conv_out")
        d = f"{name}.dec_att"
        conv(f"{to}.join", f"{d}.conv1")
        conv(f"{to}.mean", f"{d}.global_avg_pool.1")
        for i, s in enumerate(["aspp1", "aspp_deforms.0", "aspp_deforms.1", "aspp_deforms.2"]):
            conv(f"{to}.deform.{i}.offset", f"{d}.{s}.conv.offset")
            conv(f"{to}.deform.{i}.modulator", f"{d}.{s}.conv.modulator")
            conv(f"{to}.deform.{i}.conv", f"{d}.{s}.conv.conv", w[f"{d}.{s}.bn.weight"], w[f"{d}.{s}.bn.bias"])
    block("squeeze", "squeeze_module.0")
    for i in (4, 3, 2, 1):
        block(f"block{i}", f"decoder.block{i}")
        conv(f"image{i}.conv1", f"decoder.ipt_blk{i + 1}.conv1")
        conv(f"image{i}.conv2", f"decoder.ipt_blk{i + 1}.conv_out")
        if i > 1:
            conv(f"side{i}", f"decoder.lateral_block{i}.conv")
            conv(f"gate{i}.conv1", f"decoder.gdt_convs_{i}.0")
            conv(f"gate{i}.conv2", f"decoder.gdt_convs_attn_{i}.0")

    # The last two convolutions on the full image and its share of the output layer have nothing non-linear between them. As one
    # table: what pixel p + (second tap) + (first tap) adds to the output at p, and what the first bias adds per second tap.
    head = w["decoder.conv_out1.0.weight"][0, :, 0, 0]
    n = w["decoder.block1.conv_out.weight"].shape[0]
    first, second = w["decoder.ipt_blk1.conv1.weight"], w["decoder.ipt_blk1.conv_out.weight"]
    tap = np.einsum("o,omyx->myx", head[n:], second)
    out.append(("matte.full.taps", F32, np.einsum("myx,mcvu->yxvuc", tap, first).reshape(9, 27), (9, 27)))
    put("full.bias1", np.einsum("myx,m->yx", tap, w["decoder.ipt_blk1.conv1.bias"]).reshape(9))
    put("full.bias2", np.array([head[n:] @ w["decoder.ipt_blk1.conv_out.bias"] + w["decoder.conv_out1.0.bias"][0]]))
    put("head.weight", head[:n].reshape(1, n))
    # stored block after block
    order = lambda t: (t[0].split(".")[:2], int(t[0].split(".")[2]) if ".blocks." in t[0] else -1, t[0])
    meta = [kv("general.architecture", "rmbg"), kv("swin.dim", 192), kv("swin.window", 12), kv("swin.depths", DEPTHS)]
    write_gguf(path, meta, sorted(out, key=order))



def main():
    source, path = sys.argv[1:]
    if source.endswith(".safetensors"):
        ben3(fold(dict(read_safetensors(source))), path)
    else:
        rmbg(read_gguf(source), path)


main()
