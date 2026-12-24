#!/usr/bin/env python3
"""RigAnything's checkpoint -> GGUF. Needs only numpy.

  convert_rig.py riganything_ckpt.pt OUT.gguf

Matrices become f16, norms, biases and the start token stay f32. Rows are stored one after the other, as src/rig.cu reads them.
"""
# Ported from RigAnything, https://github.com/Isabella98Liu/RigAnything, Copyright (c) 2025, Adobe Inc. and its licensors. All rights
# reserved. This file is under the Adobe Research License, licenses/RigAnything.txt: noncommercial research purposes only.
import sys
from gguf_file import F16, F32, kv, write_gguf
from torch_file import read_torch

RENAME = {"transformer.": "blocks.", "transformer_input_layernorm.": "input_norm.", "diffloss.net.": "diff.",
          "adaLN_modulation.1.": "ada."}


def main():
    source, out = sys.argv[1:]
    tensors = []
    for name, x in read_torch(source)["model"].items():
        if "_cache" in name or "attention_mask" in name:
            continue
        for a, b in RENAME.items():
            if name.startswith(a) or a.startswith("ada"):
                name = name.replace(a, b)
        # Two parts, loaded one after the other: what looks at the surface, and what makes joints from that
        part = "rig" if name.startswith(("blocks.", "input_norm.", "pc_tokenizer.", "skinning_mlp.")) else "rig_joints"
        tensors.append((f"{part}.{name}", F16 if x.ndim == 2 else F32, x, x.shape))
    meta = [kv("general.architecture", "riganything"), kv("rig.points", 1024), kv("rig.joints", 64), kv("rig.dim", 1024),
            kv("rig.head_dim", 16), kv("rig.layers", 12), kv("rig.diffusion_blocks", 3)]
    write_gguf(out, meta, sorted(tensors, key=lambda t: t[0]))


main()
