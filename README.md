# flito.cpp

**Warning**: This line is the only part I wrote or reviewed short of yelling at Claude when I remembered it existed to either make it faster, use less VRAM or make the models prettier/move better. I did say please and thank you though.

Type "a grumpy dwarf blacksmith", or drop in a photo or a drawing, and get a textured, rigged, animated 3D character (.glb) a few
seconds later. Native C++/CUDA, one process, under 0.8 GiB of VRAM, no Python at run time.

![Eight drawn pictures, each next to the 3D model made from it](docs/examples.jpg)

| | RTX 3060 | RTX 5060 Ti |
|---|---|---|
| Text to picture, 768 x 768 | 3.6 s | 1.4 s |
| Photo to textured, rigged model with one animation | 5.2 s | 3.4 s |
| Text to textured, rigged model with two animations, prompt seen before | 7.7 s | 4.6 s |
| Highest VRAM use | 0.65 GiB | 0.73 GiB |

Weights already in RAM, nothing else on the card.

## Start

You need Linux, an NVIDIA RTX 30, 40 or 50, and Docker with the [NVIDIA Container Toolkit](https://docs.nvidia.com/datacenter/cloud-native/container-toolkit/latest/install-guide.html). Then:

    mkdir flito && cd flito
    curl -O https://raw.githubusercontent.com/dbrain/flito.cpp/main/compose.yaml
    docker compose run --rm get-models          # once: downloads 28 GB, converts, tidies up
    docker compose up -d

Open http://localhost:8098, type what you want, done. The first job reads the weights from disk and takes 10 to 20 seconds longer.

- **Card:** 1 GiB of free VRAM. Measured on the two above; RTX 40 should work and is untested. RTX 20 and older don't.
- **Driver:** 580 or newer is what NVIDIA asks for with CUDA 13; tested with 620.
- **CPU and RAM:** AVX2, and about 12 GB of free RAM with everything loaded; 4 GB without the drawing model.
- **Disk:** 12 GB for the models, about 40 GB free while they are converted.
- **VRAM to spare:** `FLITO_KEEP=text docker compose up -d` keeps the text encoder on the card, for about 4 GB. A picture then takes 2.8 s instead of 4.0 s on an RTX 3060.
- **Which card:** `FLITO_GPU=1 docker compose up -d`, by number or UUID from `nvidia-smi -L`. `FLITO_PORT` changes the port. For more than one, see [Several cards](#several-cards).
- **No login:** anyone who can reach the port can use it. Don't put it on the internet as it is.
- **Newer version:** `docker compose pull && docker compose up -d`. If you have `moss-2step-q4.gguf`, it still works; `get-models` fetches its successor with a better
  text encoder (Q4 instead of Q3), and then the old file can go.

`get-models` can be stopped and run again; it goes on where it was. `--only shape,matte` fetches a part: `shape` is required, `matte` removes
backgrounds, `rig` makes skeletons, `motion` animates them, `draw` turns text into pictures. `--rmbg` adds a second background remover.

## Licences

The code written for this repository is MIT-0: do what you want with it. The parts that come from other projects keep their licences, listed in `NOTICE`.

**What you run is for non-commercial use.** Several of the weights say so, and so does the code of the rigging step, which is a port of Adobe's RigAnything
(`src/rig.cu`, `src/rig.hpp`, `tools/convert_rig.py`: noncommercial research only).

| Model | For | Weights |
|---|---|---|
| [FLiTo](https://huggingface.co/apple/FLiTo) (Apple) | shape and colour | research only, non-commercial |
| [RigAnything](https://huggingface.co/Isabellaliu/RigAnything) (Adobe) | skeleton | research only, non-commercial |
| [UniMate](https://huggingface.co/Linzhan/UniMate) | animation | CC BY-NC 4.0 |
| [BEN3](https://huggingface.co/PramaLLC/BEN3) | background removal | MIT, on Meta's DINOv3 (its own licence) |
| [RMBG-2.0](https://huggingface.co/briaai/RMBG-2.0) (BRIA), optional | background removal | non-commercial |
| [MOSS-Image](https://huggingface.co/unsloth/MOSS-Image-SFT-GGUF) with a [2-step LoRA](https://huggingface.co/lvladikov/MOSS-SFT-Distill-2step-LoRA), Qwen3.5-9B | drawing | Apache 2.0 |

None were trained or changed here: they are merged, quantized and stored in another order. `tools/get_models.py` lists every file, pinned and with its checksum.

## Use

The page does everything the API does: describe or upload, pick what kind of thing it is, type motions, export. Describe materials and
parts; short prompts give the model much freedom. The kind matters: "Person" gets a pose that rigs well, "Vehicle or ship" a side view.

    curl -H 'content-type: application/json' -o dwarf.glb localhost:8098/v1/generate \
         -d '{"prompt": "a grumpy dwarf blacksmith", "pose": "person", "animations": {"Walk": "a person walks forward"}}'
    curl -F image=@photo.png -o thing.glb localhost:8098/v1/generate
    curl -F image=@photo.png -o cut.png localhost:8098/v1/matte

**From an LLM:** [docs/llm.md](docs/llm.md) has instructions for it, a tool definition, and a script that goes from one line to a model:
`python3 examples/describe.py "a santa made of bread" --llm http://localhost:11434/v1`.

Every step also runs alone: `/v1/draw`, `/v1/matte`, `/v1/generate` with `"texture": false` for just the shape, and `/v1/rig` and `/v1/animate` for
any .glb, also one that was not made here. The API is described at the top of `src/server.cpp`. Characters get empty nodes `Grip Right` and
`Grip Left`, things made with `"held": true` get `Grip`: laying one over the other puts the thing into the hand (`src/grip.hpp`).

## Skeletons

What stands on two legs with two arms gets Mixamo's skeleton: its bone names (`mixamorig:Hips` ...), its axes, no main bone missing, in a T-pose with
palms down, feet on the ground and looking along +z, as glTF asks. Mixamo's own walk and run clips play on it by bone name alone. Checked with
the clips of three.js's two sample characters. By its source, Godot's bone mapper finds these names. No engine was tried itself; Unreal's automatic
retargeting may want a ready-made Mixamo IK rig.

- A lopsided skeleton is made again with other seeds, up to four times. A robe that hides the legs gets some.
- Arms that touch the body in the picture have grown together with it. They stay down, as in an A-pose, since lifting them would tear the skin.
- Everything else has plain names such as `Tail 2`: animals, birds, dinosaurs, and very wide gowns, where no arms are found. Crossed arms rarely work.
- `"skeleton": "plain"` leaves the pose and names alone. `metadata.skeleton` of a job says which it was and which bones were added.

What it does well and not so well:

- Animations are good for people and four-legged animals. Birds and fish hardly move. Snakes and worms get computed clips.
- The network never sees the back of a thing or of a hand, and makes it up: now and then with too many fingers. Try another seed.
- Wheels and rotors are part of the body and don't turn.

Server options (`command:` in `compose.yaml`): `--models DIR` takes what `get-models` made, or name files one by one with `--model`, `--matte`,
`--rig`, `--motion` and `--draw`. The GPU is given back after `--gpu-idle` seconds (30) and the RAM after `--ram-idle` (900); 0 means never.
`--preload` loads everything at start, `--min-free` is how many GiB of VRAM must be free to begin (1.0). For a scheduler that shares the card:
`/v1/gpu/status`, `/v1/gpu/trim` and `/unload`.

With VRAM to spare, `--keep` (`FLITO_KEEP` for `compose.yaml`) leaves weights on the GPU between jobs instead of streaming them each time. The results are the same. On an RTX 3060, with long prompts
and a 4-bit text encoder:

| `--keep` | Highest VRAM use | Text to picture | Picture, cut-out, rigged model, two animations |
|---|---|---|---|
| `none` (default) | 0.7 GiB | 4.0 s | 9.8 s |
| `text`: what reads the prompt | 4.7 GiB | 2.8 s | 8.7 s |
| `draw`: all of the drawing model | 7.5 GiB | 2.5 s | 8.5 s |
| `all` | 10.9 GiB | 2.6 s | 7.9 s |

What doesn't fit, with `--spare` GiB (1.5) left free, is streamed. When others take that room, flito gives weights up again between jobs, the last stage first. That
takes it up to a second or so: a scheduler had better ask first, with `POST /v1/gpu/trim` and `{"keep": "none"}`, `"text"` or `"draw"`, or `{"free_mib": 6000}`, or set a
limit for a while with `{"keep_mib": 4500, "seconds": 600}`.
With `--keep`, the GPU and the RAM are not given back when idle, unless `--gpu-idle` or `--ram-idle` says so.

### Several cards

One server can use several cards, with one queue and one copy of the weights in RAM. Name each with `--gpu`, by UUID or number from `nvidia-smi -L`, and
give all of them to the container (`device_ids` in `compose.yaml`):

    command: ["--models", "/models", "--gpu", "GPU-3b9a...,keep=text", "--gpu", "GPU-bd93...,keep=none,min-free=1.0"]

- After the UUID may come `keep`, `min-free`, `spare` and `gpu-idle` for that card. What is left out is as `--keep`, `--min-free`, `--spare` and `--gpu-idle` say.
- The most urgent waiting job goes to the fastest card that is idle (cores times clock) and has room. A card with less than `min-free` GiB takes none. Only if no card has
  room for `--wait-for-gpu` seconds (60) does a job fail.
- A request's `"gpu"` asks for one card; left out, any will do. The job's `"gpu"` says which it was.
- Not yet run on two physical cards: tested with two workers on one.
- `/v1/gpu/trim` is for all cards unless it has a `"gpu"`. `/v1/gpu/status` tells about the first card named, with all of them in `"cards"`, or about the one in `?gpu=`.

The `cache` volume keeps the kernels that CUDA's libraries compile for an RTX 50 on first use. Without it, that costs about 14 seconds per new container.

## Development

    git clone --recurse-submodules https://github.com/dbrain/flito.cpp && cd flito.cpp
    docker compose build                        # the image, from your copy: a few minutes

Or without the image, for quick rebuilds:

    ./dev.sh image && ./dev.sh build
    ./dev.sh run build/flito --model models/flito-4step-f16.gguf --matte models/ben3-f16.gguf --rig models/rig-f16.gguf \
        --motion models/motion-f16.gguf --animate "walk=a person walks forward" --image photo.png --out out/walking.glb
    ./dev.sh run build/flito-draw --draw models/moss-2step-q4-text-q4.gguf --prompt "a grumpy dwarf blacksmith" --out out/dwarf.png

`FLITO_GPU` picks the card here too. In `build/flito`, `--draw`, `--prompt` and `--pose` take the place of `--image`; `--hollow` skips the filling, `--full-mesh X.glb` also saves
the mesh before simplifying, `--faces` and `--atlas` set the budget. The 1-step FLiTo works too: `tools/convert_gguf.py` without `--ckpt`, and `--steps 1`.

Checks against PyTorch's results, which are not in the repository (`FLITO_HANDOFF=folder` shows a folder as `/handoff`):

- `flito-check`: every stage on its golden input, then the whole chain. `--ggml` runs the older, slow ggml versions of the
  networks instead; `--exact` with an f32 GGUF does the same in full float32, as the reference.
- `flito-matte-check`, `flito-rig-check`, `flito-motion-check`: those networks against float32 Python.
- `flito-mesh`: the mesh decoder and FlexiCubes in more detail. `npy-compare A.npy B.npy`: any two float arrays.
- `tools/image_test` compares picture models by what the pipeline makes of them.
- `FLITO_PROFILE=1` prints time per kind of work. `FLITO_SLOTS=N` changes how many transformer blocks stay in VRAM; more is hardly faster.

Notes:

- The drawing model is streamed from RAM: 4 GB for the text encoder (Q4_K_M), 2 x 2.7 GB for the transformer (Q4_K). With the transformer at Q3
  pictures get visibly rougher. A Q3 text encoder is twice as far from the 8-bit one as Q4 and now and then adds a hand; a 2-bit text encoder drew a robot nurse as a human one. 512 x 512 needs less, 1024 x 1024 about 0.92 GiB.
- Matting networks always see 1024 x 1024, so VRAM doesn't depend on the image's size. RAM grows to about 2.5 GiB at 100 megapixels; more than 128 are refused.
- ggml is upstream v1.3.0, unpatched. Its CUDA flash attention has no 32-wide heads; they are zero-padded to 40.
- `networks.cu` runs the networks: f16 matmuls through cuBLAS or `half_gemm.cu`, FlashAttention 2 kernels (`thirdparty/flash_attention`, with
  `src/shim` in place of PyTorch's headers), float32 residuals, and weights streamed block by block from pinned RAM.
- The converter stores the transformer's matrices and the occupancy decoder's convolutions in the order the CUDA code reads
  fastest (GGUF key `flito.arranged`). Files without that key still work: `Weights::arrange` does it on loading, in about 0.4 s.
- RTX 40 and 50 have tensor cores that are twice as fast if they also add up in half precision, which costs accuracy over long sums.
  `half_gemm.cu` and `HalfSums` in `attention.cuh` add 64 products in half and the rest in float: faster, and the results are as close to
  PyTorch's. The 4-bit drawing model adds up all in half. What leaves half's range (the caption encoder, un-normalized attention) does not.
  `FLITO_HALF_SUMS=0` turns this off, `1` forces it. The GPU decides (`gpu_likes_half_sums`); an RTX 30 takes the old path. The two want the
  transformer's matrices in different orders. Where both kinds of card share the weights, they are in the order of the RTX 40 and 50.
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
- `gltf.cpp` writes our models and adds skeletons and clips to any .glb. `game_asset.cpp` makes models a game can use as they are, for `/v1/image-to-rig`.
- `humanoid.cpp` turns a two-legged body into Mixamo's skeleton and T-pose.
- `parts.cpp` works out which chain of bones is which: from the request's `parts` ("wing", flap, 2) where the skeleton has them, else
  from its shape. It names the bones, gives UniMate its labels, says which way the model looks and how each part moves. A skeleton
  without all that was asked for is made again, up to six times at 0.3 s each, and the best is kept. Try it on a rigged file
  without a GPU: `build/flito-parts model.glb wing:flap:2 leg:swing:2`.
- `rig_mesh.cpp` moves parts that lie far outside the limb they were given to (hair along an arm, a cape behind a leg) to what
  they hang from. `FLITO_KEEP_WEIGHTS=1` turns that off.
- `png.cpp` compresses on all cores; `matte.cpp` cleans the edges in tiles, only where the mask is soft.
- Custom CUDA lives in `src/*.cu`. `fill.cu` explains how hollow models are made solid.
- `jpeg.cpp` compresses the textures on the CPU, in stripes: nvJPEG 13.3 fails on RTX 50.
