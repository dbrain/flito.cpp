# flito.cpp

One image -> textured, rigged, animated GLB. Native C++/CUDA on ggml, tuned for the RTX 3060. No Python at runtime.
Plan and background: `/home/dbrain/handoffs/docker/flito/HANDOFF-flito-cpp-port.md`.

The server has a web page at `/` (`ui/`): describe something or drop a photo, get a moving character, type motions, export.

1. Matting, only if the image has no transparency or it is asked for: BEN3 (0.4 s, 0.40 GiB) or RMBG-2.0 (0.45 s, 0.43 GiB).
2. Shape and colour (Apple's FLiTo): solid mesh -> 21k faces, unwrapped, 2048 px colour and normal maps: 4.4-4.6 s, 0.53 GiB.
3. Optional skeleton and skinning weights (RigAnything): 0.35-0.65 s, 0.59-0.62 GiB, the peak of the whole run.
4. Optional animations from text prompts (UniMate), two seconds each: 0.3 s per clip, 0.33 GiB. Skeletons of 5 to 64 joints.

Any step also runs alone: `/v1/matte`, `/v1/generate` with `"texture": false` for just the shape, `/v1/rig` and `/v1/animate` for any .glb,
also one that was not made here (`--glb` on the command line). Only the networks a job uses are loaded.

Photo to model with four animations: 6-8 s on the 3060, depending on what else the machine does. Up to about 11.6 s seen
while an LLM was generating on the same card.

    git submodule update --init && git -C thirdparty/flash_attention submodule update --init csrc/cutlass
    ./dev.sh image && ./dev.sh build
    W=/home/dbrain/handoffs/docker/flito
    python3 tools/convert_gguf.py $W/weights models/flito-4step-f16.gguf --overlay $W/weights4
    ./dev.sh run build/flito --model models/flito-4step-f16.gguf --image /handoff/inputs/miku.png --out out/miku.glb

    ./dev.sh run build/flito --model models/flito-4step-f16.gguf --matte models/ben3-f16.gguf --rig models/rig-f16.gguf \
        --motion models/motion-f16.gguf --animate "walk=An object walks forward." --image photo.png --out out/walking.glb

Text works in place of a photo: `--draw models/moss-2step-q4.gguf --prompt "a grumpy dwarf blacksmith" --pose person`, or `"prompt"` and
`"pose"` in a request; `/v1/draw` only draws. This is MOSS-Image with a 2-step LoRA: 3.9 s for 768 x 768, 2.7 s when only the seed changes,
at 0.64 GiB (512 x 512: 3.5 s, 0.52 GiB; 1024 x 1024: 5.5 s, 0.92 GiB). Nearly all of that is weights crossing PCIe (3 GB for the text encoder, 2 x 2.7 GB for the transformer), so `flito-draw --blocks 42`,
which keeps the transformer on the GPU, saves 0.5 s for 2.3 GiB more. To make the file: `tools/merge_moss_lora.py`, then stable-diffusion.cpp's
`sd-cli -M convert --type q4_K`, then `tools/convert_moss.py` with Qwen3.5-9B-Q3_K_M. At Q3 the transformer's pictures get visibly rougher;
a 2-bit text encoder drew a robot nurse as a human one. Sources on Hugging Face: `unsloth/MOSS-Image-SFT-GGUF` (BF16), `lvladikov/MOSS-SFT-Distill-2step-LoRA`,
`unsloth/Qwen3.5-9B-GGUF` (Q3_K_M) and `unsloth/MOSS-Image-SFT-FP8` (VAE and tokenizer). `tools/image_test` compares picture models by what the pipeline makes of them.

The other models are converted with `tools/convert_matte.py` (from vision.cpp's ben3-F16.gguf or RMBG-2.0-F16.gguf), `tools/convert_rig.py`
(RigAnything's safetensors) and `tools/convert_motion.py` (UniMate's checkpoint and flan-t5-base; needs torch). Each says how.

The 1-step model works the same way: convert without `--overlay` and pass `--steps 1`. `--hollow` skips the filling,
`--full-mesh X.glb` also saves the mesh before simplifying, `--faces` and `--atlas` set the budget.

Server (`docker build -t flito:latest -f docker/Dockerfile .`, or `build/flito-server`): the API is described at the top of
`src/server.cpp`. It is the SPAR3D service's plus `animations`, `held` for weapons, and `hold_poses`. Characters get empty nodes `Grip Right` and `Grip Left`, held things get `Grip`: laying one over the other puts the thing into the hand (`src/grip.hpp`). Pass `--matte` (once per network; the first is the default), `--rig` and `--motion` for what they do.
`/v1/matte` returns just the cut-out image and has knobs for the mask. Its networks always see 1024 x 1024, so VRAM doesn't depend on
the image's size; RAM grows to about 2.5 GiB and time to 6 s at 100 megapixels, and more than 128 are refused.
The GPU is given back after `--gpu-idle` seconds (30 by default), or when a scheduler asks: `/v1/gpu/status` and `/unload`.

Checks against the PyTorch goldens (4-step in `/handoff/goldens4`, 1-step in `/handoff/goldens`):

- `flito-check`: every stage on its golden input, then the whole chain. `--ggml` runs the older, slow ggml versions of the
  networks instead; `--exact` with an f32 GGUF does the same in full float32, as the reference.
- `flito-matte-check`, `flito-rig-check`, `flito-motion-check`: those networks against float32 Python (goldens in `out/gold_*`, not in the repository).
- `flito-mesh`: the mesh decoder and FlexiCubes in more detail.
- `npy-compare A.npy B.npy`: any two float arrays.
- `FLITO_PROFILE=1` prints time per kind of work. `FLITO_SLOTS=N` changes how many transformer blocks stay in VRAM.

Notes:

- ggml is upstream v1.3.0, unpatched. Its CUDA flash attention has no 32-wide heads; they are zero-padded to 40.
- `networks.cu` runs the networks: f16 matmuls through cuBLAS, FlashAttention 2 kernels (`thirdparty/flash_attention`, with
  `src/shim` in place of PyTorch's headers), float32 residuals, and weights streamed block by block from pinned RAM.
- The converter stores the transformer's matrices and the occupancy decoder's convolutions in the order the CUDA code reads
  fastest (GGUF key `flito.arranged`). Files without that key still work: `Weights::arrange` does it on loading, in about 0.4 s.
- GPU arrays come from CUDA's memory pool, which `pipeline.cpp` empties after every stage so that the peak stays low.
- `attention_64.cu` uses another block size than FlashAttention would: 8% faster on the 3060. The transformer is three
  quarters of the run and the card is at its power limit there.
- `rmbg.cu` and `ben3.cu` share `maps.cuh`, where every convolution is a gather and one matmul. RMBG's encoder takes the image at
  both sizes together; BEN3's last layers go over the image in strips. BEN3 has cleaner edges and sees through glass, RMBG keeps
  more loose hairs.
- `rig.cu` makes one joint after another and needs all its transformer's weights at once, which sets the peak.
- `motion_net.cu` samples with Adams-Bashforth in 12 evaluations, closer to the adaptive solver than 24 of the midpoint rule.
  Finger chains are left out while animating, except one per hand.
- `pipeline.cpp` is the whole job. The CPU simplifies (meshoptimizer) and unwraps (xatlas), both in pieces on all cores, while
  the GPU decodes the splats and makes the skeleton, and spreads the skinning weights while the GPU makes the motion. The GPU never
  waits for it, and two networks at once would only raise the peak. `texture.cu` bakes at the end. Its header explains how the photo is fitted and colours are matched.
- `crawl.cpp` gives snakes and worms a chain of bones read off the shape, lays them on the ground and computes their clips (`"limbless"` in a request)
- `cut_drawing` in `matte.cpp` cuts a drawing out of its paper and keeps what the outlines enclose (`"matting": "drawing"`)
- `facing.cpp` finds which way a vehicle points: a request's `"facing"` says roughly (`"right"` for one drawn from the side), the shape's mirror symmetry
  says exactly. Without it the side that the image shows counts as the front.
- `gltf.cpp` writes our models and adds skeletons and clips to any .glb. `game_asset.cpp` is Paperworld's contract, for `/v1/image-to-rig`.
- `parts.cpp` works out which chain of bones is which: from the request's `parts` ("wing", flap, 2) where the skeleton has them, else
  from its shape. It names the bones, gives UniMate its labels, says which way the model looks and how each part moves. A skeleton
  without all that was asked for is made again, up to six times at 0.3 s each, and the best is kept. Try it on a rigged file
  without a GPU: `build/flito-parts model.glb wing:flap:2 leg:swing:2`.
- `rig_mesh.cpp` moves parts that lie far outside the limb they were given to (hair along an arm, a cape behind a leg) to what
  they hang from. `FLITO_KEEP_WEIGHTS=1` turns that off.
- `png.cpp` compresses on all cores; `matte.cpp` cleans the edges in tiles, only where the mask is soft.
- Custom CUDA lives in `src/*.cu`. `fill.cu` explains how hollow models are made solid.
- Builds and runs happen in `flito-dev:builder`; the host has no cuBLAS.
