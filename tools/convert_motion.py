#!/usr/bin/env python3
"""UniMate + the encoder of flan-t5-base -> one GGUF. Needs only numpy.

  convert_motion.py UNIMATE_DIR T5_DIR OUT.gguf

T5_DIR holds model.safetensors and spiece.model of google/flan-t5-base.
UNIMATE_DIR holds config.json, dataset_stats.npy and one checkpoints/checkpoint_step_*.pt; the EMA weights are taken.
The text embeddings of all joint labels are computed here, so that only prompts need the text encoder at run time.
"""
import glob, json, os, sys
import numpy as np
from gguf_file import F16, F32, kv, read_safetensors, write_gguf
from t5 import encode, read_pieces, tokenize
from torch_file import read_torch

SIDED = ["Thigh", "Shin", "Foot", "Toe", "Shoulder", "Upper Arm", "Forearm", "Hand", "Finger", "Thumb Finger", "Index Finger",
         "Middle Finger", "Ring Finger", "Pinky Finger", "Ear", "Wing"]
LABELS = ["Bone", "Root", "Hips", "Spine", "Neck", "Head", "Tail", "Tentacle"] + [f"{s} {n}" for n in SIDED for s in ("Left", "Right")]


def main():
    source, t5, out = sys.argv[1:]
    config = json.load(open(os.path.join(source, "config.json")))
    model = config["model"]
    want = dict(attention="graph", text_cond="adaln", use_spectral_rope=True, use_signnet=True, use_graph_attn_bias=True, share_graph_attn_bias=False,
                use_joint_name_emb=True, use_depth_emb=True, use_graph_emb=False, concat_parent_features=True, inject_tpos_to_adaln=True)
    assert all(model[k] == v for k, v in want.items()), "another variant of UniMate"
    ckpt, = glob.glob(os.path.join(source, "checkpoints", "*.pt"))
    ckpt = read_torch(ckpt)
    names = [k for k in ckpt["model_state_dict"]]
    ema = ckpt["ema_state_dict"]["shadow_params"]
    # The EMA list follows model.parameters(): the state dict's order without buffers and without repeats of shared modules
    # (one rotary encoder is registered in every block).
    params, seen = [], set()
    for k in names:
        if ".rope." in k:
            continue
        params.append(k)
    assert len(params) == len(ema), (len(params), len(ema))
    tensors = []
    for k, x in zip(params, ema):
        assert x.shape == ckpt["model_state_dict"][k].shape, k
        small = x.ndim != 2 or "graph_" in k or "spectral" in k or "embedding" in k and "blocks" in k
        k = k.replace("transformer_blocks.", "blocks.").replace("adaLN_modulation.1.", "ada.")
        tensors.append((f"motion.{k}", F32 if small else F16, x, x.shape))
    stats = np.load(os.path.join(source, "dataset_stats.npy"), allow_pickle=True).item()
    stats = [stats[k] for k in ("objaverse", "mixamo", "truebones")]
    for name in ("mean", "std"):
        rows = [np.stack([s[f"{name}_root"], s[f"{name}_local"]]).astype(np.float32) for s in stats]
        assert all((r == rows[0]).all() for r in rows), "one normalization for all datasets expected"
        tensors.append((f"motion.{name}", F32, rows[0], rows[0].shape))

    s = {k: x for k, x in read_safetensors(os.path.join(t5, "model.safetensors")) if k.startswith(("encoder.", "shared."))}
    pieces, scores, usable = read_pieces(os.path.join(t5, "spiece.model"))
    layers = 1 + max(int(k.split(".")[2]) for k in s if k.startswith("encoder.block."))
    labels = np.stack([encode(s, layers, tokenize(l, pieces, scores, usable)).mean(0) for l in LABELS]).astype(np.float32)
    tensors.append(("motion.label_embeddings", F32, labels, labels.shape))
    for b in range(layers):
        p = f"encoder.block.{b}.layer."
        qkv = np.concatenate([s[f"{p}0.SelfAttention.{n}.weight"] for n in "qkv"])
        gate = np.concatenate([s[f"{p}1.DenseReluDense.{n}.weight"] for n in ("wi_0", "wi_1")])
        for name, x in dict(norm1=s[p + "0.layer_norm.weight"], qkv=qkv, out=s[p + "0.SelfAttention.o.weight"], norm2=s[p + "1.layer_norm.weight"],
                            gate=gate, down=s[p + "1.DenseReluDense.wo.weight"]).items():
            tensors.append((f"text.blocks.{b}.{name}.weight", F16 if x.ndim == 2 else F32, x, x.shape))
    tensors.append(("text.norm.weight", F32, s["encoder.final_layer_norm.weight"], (768,)))
    x = s["encoder.block.0.layer.0.SelfAttention.relative_attention_bias.weight"]
    tensors.append(("vocab.distance", F32, x, x.shape)) # host only
    tensors.append(("vocab.embedding", F16, s["shared.weight"], s["shared.weight"].shape))
    tensors.append(("vocab.scores", F32, np.where(usable, scores, -1e9).astype(np.float32), scores.shape))
    meta = [kv("general.architecture", "unimate"), kv("general.license", "CC BY-NC 4.0 (UniMate), Apache 2.0 (flan-t5-base)"),
            kv("motion.layers", model["num_layers"]), kv("motion.dim", model["latent_dim"]), kv("motion.heads", model["num_heads"]),
            kv("motion.frames", config["dataset"]["max_motion_length"]), kv("motion.max_depth", config["dataset"]["max_depth"]),
            kv("motion.eigenvectors", model["max_freqs"]), kv("motion.queries", model["num_tpos_queries"]),
            kv("text.layers", layers), kv("text.dim", 768), kv("text.heads", 12),
            kv("motion.labels", LABELS), kv("vocab.pieces", pieces)]
    write_gguf(out, meta, sorted(tensors, key=lambda t: t[0]))


main()
