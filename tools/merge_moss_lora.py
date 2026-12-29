#!/usr/bin/env python3
"""MOSS-Image in BF16 GGUF + a LoRA (exact format, strength 1) -> the same GGUF with the LoRA merged in, matrices in F16.

  merge_moss_lora.py MODEL-BF16.gguf LORA.safetensors OUT.gguf

F16 because rounding the sum to BF16 loses part of the LoRA. Same size and layout, so only the types in the header change.
"""
import os, struct, sys
import numpy as np
from gguf_file import gguf_layout, read_safetensors

F32, F16, BF16 = 0, 1, 30


def main():
    model, lora, out = sys.argv[1:]
    parts = dict(read_safetensors(lora))
    deltas = {k[len("diffusion_model."):-len(".lora_down.weight")]: k[:-len(".lora_down.weight")] for k in parts if k.endswith(".lora_down.weight")}
    info, start = gguf_layout(model)
    names = {n.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.") for n, *_ in info}
    missing = [d for d in deltas if d + ".weight" not in names]
    assert not missing, f"the model lacks {missing[:4]}"
    source = np.memmap(model, np.uint8, "r")
    used = 0
    with open(out + ".tmp", "wb") as f:
        head = bytearray(source[:start].tobytes())
        for _, _, kind, at, _ in info:
            if kind == BF16:
                head[at:at + 4] = struct.pack("<I", F16)
        f.write(head)
        for name, shape, kind, _, offset in sorted(info, key=lambda t: t[4]):
            f.seek(start + offset)
            n = int(np.prod(shape))
            raw = source[start + offset:start + offset + n * (4 if kind == F32 else 2)]
            layer = name.removeprefix("model.diffusion_model.").removeprefix("diffusion_model.").removesuffix(".weight")
            if kind == F32:
                assert layer not in deltas, name
                f.write(raw.tobytes())
                continue
            assert kind == BF16, f"{name} has type {kind}"
            raw = raw.view(np.uint16).reshape(shape)
            if layer in deltas:
                p = deltas[layer]
                down, up = parts[p + ".lora_down.weight"], parts[p + ".lora_up.weight"]
                scale = float(parts[p + ".alpha"].reshape(-1)[0]) / down.shape[0]
                used += 1
            rows = max(1, (1 << 20) * shape[0] // n) # in small pieces: memory gets reused, new memory can be slow
            for i in range(0, shape[0], rows):
                x = (raw[i:i + rows].astype(np.uint32) << 16).view(np.float32)
                if layer in deltas:
                    x = x + (up[i:i + rows] @ down) * scale
                assert np.abs(x).max() < 65504, f"{name} overflows f16"
                f.write(x.astype(np.float16).tobytes())
        f.truncate(max(f.tell(), len(source)))
    assert used == len(deltas), (used, len(deltas))
    os.replace(out + ".tmp", out)
    print(f"{out}: merged {used} matrices")


main()
