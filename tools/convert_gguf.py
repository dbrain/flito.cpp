#!/usr/bin/env python3
"""FLiTo -> one GGUF. Needs only numpy.

  convert_gguf.py WEIGHTS_DIR OUT.gguf [--ckpt flito_4step_mfinit.ckpt] [--type f16|f32] [--only mesh,occ]

WEIGHTS_DIR: OzzyGT/flito_1step_diffusers, all but the transformer and the adapter if --ckpt is given.
--ckpt: one of Apple's own checkpoints (apple/FLiTo), for its transformer and image adapter. The decoders are the same in all of them.
Linear weights and 3D convolutions take --type; norms, biases, embeddings and a few small matrices stay F32.
Sparse 3x3x3 convolutions of the mesh decoder are stored ready for one GEMM per call:
  conv2: [27*in, out], taps (dx,dy,dz) lexicographic, dz fastest.
  conv1: [8, 8*in, out]. Its input is the parent's features copied to 8 children, so the 27 taps of child octant o
         only ever read 8 distinct parents; the taps that share a parent are summed here.
"""
import argparse, json, os, re
import numpy as np
from gguf_file import F16, F32, kv, read_safetensors, write_gguf
from torch_file import read_torch

COMPONENTS = {"image_encoder": "enc", "image_adapter": "adapt", "transformer": "dit", "voxel_decoder": "vox",
              "mesh_voxel_decoder": "mvox", "occupancy_decoder": "occ", "gaussian_decoder": "gs", "mesh_decoder": "mesh"}


def fold_conv1(w):
    """[out, in, 3, 3, 3] -> [8, 8 * in, out], see the module docstring."""
    out, cin = w.shape[:2]
    folded = np.zeros((8, 8, cin, out), np.float32)
    # child bit b, tap d in 0..2 (offset d - 1): the neighbour's parent is the near (0) or far (1) one along the axis.
    # Parent pair along an axis is (p - 1, p) for b = 0 and (p, p + 1) for b = 1.
    side = [[0, 1, 1], [0, 0, 1]]
    for o in range(8):
        bits = (o >> 2 & 1, o >> 1 & 1, o & 1)
        for dx in range(3):
            for dy in range(3):
                for dz in range(3):
                    s = side[bits[0]][dx] * 4 + side[bits[1]][dy] * 2 + side[bits[2]][dz]
                    folded[o, s] += w[:, :, dx, dy, dz].T
    return folded.reshape(8, 8 * cin, out)


# Apple's names -> the diffusers layout's, for the transformer
RENAMES = [(rf"time_embedder_dict\.time_{n}\.{a}", rf"time_embed.{i}.{b}") for i, n in enumerate(("start", "end", "delta"))
           for a, b in ((r"freqs$", "freqs"), (r"mlp\.0\.", "timestep_embedder.linear_1."), (r"mlp\.2\.", "timestep_embedder.linear_2."))]
RENAMES += [(r"cond_pos_mtx$", "time_pos_embed"), (r"z_proj\.", "latent_proj."), (r"cond_embedder\.y_proj\.fc1\.", "cond_proj_in."),
            (r"cond_embedder\.y_proj\.fc2\.", "cond_proj_out."), (r"modality_final_layers\.0\.norm\.scale$", "norm_out.weight"),
            (r"modality_final_layers\.0\.linear\.", "proj_out.")]
RENAMES += [(r"shared_blocks\.(\d+)\." + a, r"transformer_blocks.\1." + b) for a, b in (
    (r"mlp_scale$", "ff_scale"), (r"attn\.linear_out\.", "attn.to_out.0."), (r"attn\.rmsnorm_q\.scale$", "attn.norm_q.weight"),
    (r"attn\.rmsnorm_k\.scale$", "attn.norm_k.weight"), (r"norm1\.scale$", "norm1.weight"), (r"norm2\.scale$", "norm2.weight"),
    (r"mlp\.w1\.", "ff.gate_proj."), (r"mlp\.w3\.", "ff.up_proj."), (r"mlp\.w2\.", "ff.down_proj."), ("", ""))]


def apple(path):
    """The averaged transformer and the image adapter of a released checkpoint."""
    state = read_torch(path)["state_dict"]
    dit = {}
    for key, x in state.items():
        prefix = "velocity_estimator_ema.module."
        if not key.startswith(prefix):
            continue
        key = key[len(prefix):]
        if key in ("pos_mtx", "cond_embedder.y_embedding"):  # all zero; never used at inference
            assert key != "pos_mtx" or not x.any()
            continue
        qkv = re.match(r"shared_blocks\.(\d+)\.attn\.linear_qkv\.(weight|bias)$", key)
        if qkv:
            for name, part in zip("qkv", np.split(x, 3)):
                dit[f"transformer_blocks.{qkv[1]}.attn.to_{name}.{qkv[2]}"] = part
            continue
        for pattern, new in RENAMES:
            renamed, n = re.subn("^" + pattern, new, key)
            if n:
                key = renamed
                break
        dit[key] = x
    p = "patch_encoder."
    return {"dit": dit, "adapt": {"patch_embed.weight": state[p + "learnable_model.weight"], "patch_embed.bias": state[p + "learnable_model.bias"],
                                  "prefix_tokens": state[p + "learnable_paddings"]}}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights"); p.add_argument("out")
    p.add_argument("--ckpt"); p.add_argument("--type", choices=("f16", "f32"), default="f16"); p.add_argument("--only")
    a = p.parse_args()
    only = set(a.only.split(",")) if a.only else set(COMPONENTS.values())
    meta = [kv("general.architecture", "flito"), kv("general.license", "Apple ML research only, non-commercial"),
            kv("flito.latent_mean", 0.0661), kv("flito.latent_std", 1.6464), kv("flito.arranged", 1)]
    replaced = apple(a.ckpt) if a.ckpt else {}
    tensors = []
    for folder, prefix in COMPONENTS.items():
        if prefix not in only:
            continue
        root = os.path.join(a.weights, folder)
        config = json.load(open(os.path.join(root, "config.json")))
        meta += [e for k, v in config.items() if not k.startswith("_") and (e := kv(f"{prefix}.{k}", v))]
        if prefix in replaced:
            sources = [replaced[prefix].items()]
        else:
            files = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
            assert files, f"no safetensors in {root}"
            sources = [read_safetensors(os.path.join(root, f)) for f in files]
        for source in sources:
            for name, x in source:
                kind = F16 if x.ndim == 5 and a.type == "f16" else F32
                conv_in = {name: x.shape[1] if x.ndim == 5 else 0}
                if prefix == "mesh" and name.startswith("upsample") and x.ndim == 5:
                    x = fold_conv1(x) if ".conv1." in name else x.transpose(2, 3, 4, 1, 0).reshape(-1, x.shape[0])
                elif x.ndim == 5:  # ggml has 4 dims; ggml_conv_3d wants [out * in, kd, kh, kw]
                    x = x.reshape(-1, *x.shape[2:])
                elif x.ndim == 2 and name.endswith("weight") and a.type == "f16" and not name.startswith(("upsample", "proj_out")):
                    kind = F16
                full = f"{prefix}.{name}"
                shape = x.shape
                # Stored the way the CUDA code reads them fastest, under their usual shape (src/weights.hpp: arrange).
                if full.startswith("dit.transformer_blocks.") and kind == F16:
                    x = x.T
                elif prefix == "occ" and x.ndim == 4:
                    x = x.reshape(-1, conv_in[name], 27).transpose(2, 1, 0)
                tensors.append((full, kind, x, shape))
    write_gguf(a.out, meta, tensors)


main()
