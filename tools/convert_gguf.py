#!/usr/bin/env python3
"""Diffusers-layout FLiTo safetensors -> one GGUF. Needs only numpy.

  convert_gguf.py WEIGHTS_DIR OUT.gguf [--overlay DIR] [--type f16|f32] [--only mesh,occ]

--overlay: components found there win over WEIGHTS_DIR (the 4-step checkpoint only has a transformer and adapter).
Linear weights and 3D convolutions take --type; norms, biases, embeddings and a few small matrices stay F32.
Sparse 3x3x3 convolutions of the mesh decoder are stored ready for one GEMM per call:
  conv2: [27*in, out], taps (dx,dy,dz) lexicographic, dz fastest.
  conv1: [8, 8*in, out]. Its input is the parent's features copied to 8 children, so the 27 taps of child octant o
         only ever read 8 distinct parents; the taps that share a parent are summed here.
"""
import argparse, json, os
import numpy as np
from gguf_file import F16, F32, kv, read_safetensors, write_gguf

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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("weights"); p.add_argument("out")
    p.add_argument("--overlay"); p.add_argument("--type", choices=("f16", "f32"), default="f16"); p.add_argument("--only")
    a = p.parse_args()
    only = set(a.only.split(",")) if a.only else set(COMPONENTS.values())
    meta = [kv("general.architecture", "flito"), kv("general.license", "Apple ML research only, non-commercial"),
            kv("flito.latent_mean", 0.0661), kv("flito.latent_std", 1.6464), kv("flito.arranged", 1)]
    tensors = []
    for folder, prefix in COMPONENTS.items():
        if prefix not in only:
            continue
        root = a.weights
        if a.overlay and os.path.isdir(os.path.join(a.overlay, folder)):
            root = a.overlay
        root = os.path.join(root, folder)
        config = json.load(open(os.path.join(root, "config.json")))
        meta += [e for k, v in config.items() if not k.startswith("_") and (e := kv(f"{prefix}.{k}", v))]
        files = sorted(f for f in os.listdir(root) if f.endswith(".safetensors"))
        assert files, f"no safetensors in {root}"
        for f in files:
            for name, x in read_safetensors(os.path.join(root, f)):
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
