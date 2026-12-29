#!/usr/bin/env python3
"""Downloads the public weights flito.cpp was built around and converts them. Needs numpy, and flito-quantize for the drawing model.

  get_models.py [--dir models] [--only shape,draw,...] [--rmbg] [--keep]

Downloads are pinned to one revision, checked, resumed if they were cut off, and deleted once converted (--keep keeps them).
What is already there is skipped, so it can be run again at any time.
"""
import argparse, hashlib, os, shutil, subprocess, sys, time, urllib.error, urllib.request

HERE = os.path.dirname(os.path.realpath(__file__))
FLITO = ("OzzyGT/flito_1step_diffusers", "8c8ad1a573a4ffe0ce035eaeb544d8cb9e66a09b")
UNIMATE = ("Linzhan/UniMate", "12bbb516dea4216c4b3576f78fb5b459593061cd")
T5 = ("google/flan-t5-base", "7bcac572ce56db69c1ea7c8af255c5d7c9672fc2")
FP8 = ("unsloth/MOSS-Image-SFT-FP8", "8fb0d8c3a126cfd1406acaf96698dbfe9d99b680")

# name: (output, GB to download, licence, sources: (repository and revision, path, sha256, where to put it))
MODELS = {
    "shape": ("flito-4step-f16.gguf", 5.5, "Apple FLiTo: research only, non-commercial", [
        (("apple/FLiTo", "c672b01568d2541820e26509a7b577bf3607c27d"), "flito_4step_mfinit.ckpt", "fcc374ff3f55bb780f75cdb929c6c322a6dc17b7f917564bed83ea4c4a7c1cc9", "flito.ckpt"),
        *((FLITO, path, sha, "flito/" + path) for path, sha in (
            ("image_encoder/config.json", "03eee42f646659a9480f8911a81fdd81efeedd7ff39083c8e36398068daf72f5"),
            ("image_encoder/model.safetensors", "edccedab2c4e164e80833096de89a32a6e8d7365870499a066a61dbc8894b42b"),
            ("image_adapter/config.json", "43ca3b33228d6da7f99b2c44f09322dff50de54a186bbd1ac550e45aea39e8ec"),
            ("transformer/config.json", "ccb69d874ce294dffc50cf128feac4968f7002026ddc894447372bd8d0b993f1"),
            ("voxel_decoder/config.json", "6f349cf1ffe3a79be76409ee16b4c63827670c172221d3eedcb466346c63ba5e"),
            ("voxel_decoder/diffusion_pytorch_model.safetensors", "6b42ff36dcf27a32391f7bfc43ffa1542f91dea98ec7196e48e02d4706999a24"),
            ("mesh_voxel_decoder/config.json", "6f349cf1ffe3a79be76409ee16b4c63827670c172221d3eedcb466346c63ba5e"),
            ("mesh_voxel_decoder/diffusion_pytorch_model.safetensors", "eef9d013cae4d68516337050253da52f148e7a263bb2735a0b2ebed3a749a137"),
            ("occupancy_decoder/config.json", "66ba5b68f82469dfb32652b93c7350733c77558a55897e5a5d3745c7c24aa82e"),
            ("occupancy_decoder/diffusion_pytorch_model.safetensors", "7aa122e0ea083a199a441669657ae187225cb801bcd6c3db79fec896db1948bf"),
            ("gaussian_decoder/config.json", "ac4b5b131963b08cf9b60a58796ea2ae5fcaf0ae00c648a8952d8d0713935a26"),
            ("gaussian_decoder/diffusion_pytorch_model.safetensors", "ae962fd94ed28bf532c98f068d55ba0eaca28368459f13a7ed0b3a829cc69e86"),
            ("mesh_decoder/config.json", "21a518eda5ae0962d7a02e67dcca7dbd5ae72d2f524591cbd06ee87ca5029025"),
            ("mesh_decoder/diffusion_pytorch_model.safetensors", "acf4f3a5e10ac4459c6d90d3b1ac79e2881948f066c7f234f9488f558b1b4f17")))]),
    "matte": ("ben3-f16.gguf", 0.4, "BEN3: MIT, on Meta's DINOv3 (its own licence)", [
        (("PramaLLC/BEN3", "65375e59851e9ce58ca5033bfa44f4ff75aa00d5"), "ben3.safetensors", "07f3d2081eed076edc66ee9fd70531f507f6b9ee6d56e9ebc0627889b6d5dc9e", "ben3.safetensors")]),
    "rig": ("rig-f16.gguf", 2.4, "Adobe RigAnything: research only, non-commercial", [
        (("Isabellaliu/RigAnything", "30df7c0c390db1d5453c5af12da8d227c5025db6"), "riganything_ckpt.pt", "84c00971ed5c07f2906495bb4a23891058e7e1ee2afe687ada2011cd082a187a", "rig.pt")]),
    "motion": ("motion-f16.gguf", 2.2, "UniMate: CC BY-NC 4.0, non-commercial; flan-t5-base: Apache 2.0", [
        (UNIMATE, "unimate_uniml3d_f60_v3/config.json", "1ffbd379d3667de7d701ed6f3418f1c9d1a66f35d2653776255008c07c051aaa", "unimate/config.json"),
        (UNIMATE, "unimate_uniml3d_f60_v3/dataset_stats.npy", "0ff2b9ef3ea9a15b024ab0670e55f659478251501e5596f9011d5bca4cf67773", "unimate/dataset_stats.npy"),
        (UNIMATE, "unimate_uniml3d_f60_v3/checkpoints/checkpoint_step_150000.pt", "f991ddd87262c251f4681d18297a6163ab4f139daa28c86d5ef0a66771df7bc6", "unimate/checkpoints/checkpoint_step_150000.pt"),
        (T5, "model.safetensors", "1dfb70afdcedceb9f9fae2f9b68e004ad934361fb35b9b2bd50b45ea90790fc8", "t5/model.safetensors"),
        (T5, "spiece.model", "d60acb128cf7b7f2536e8f38a5b18a05535c9e14c7a355904270e15b0945ea86", "t5/spiece.model")]),
    "draw": ("moss-2step-q4-text-q4.gguf", 17, "MOSS-Image, its 2-step LoRA, Qwen3.5-9B, FLUX.2 decoder: Apache 2.0", [
        (("unsloth/MOSS-Image-SFT-GGUF", "40d3b35cea314e6069cd09bd5ac9a4005760b3b1"), "MOSS-Image-SFT-BF16.gguf", "3cf74542dcce0d22c6db2fc560bef21699bc2a9d0e19cea41f13592fd4ee7712", "moss.gguf"),
        (("lvladikov/MOSS-SFT-Distill-2step-LoRA", "124caac0696d6fa5ef0ce648bb349ba2dbb8e6c8"), "moss_sft_2step_rank_64_lora_comfyui.safetensors", "2773c509dcb906cbb58849efcce43806b5e746142298677503536586ff771664", "lora.safetensors"),
        (("unsloth/Qwen3.5-9B-GGUF", "3885219b6810b007914f3a7950a8d1b469d598a5"), "Qwen3.5-9B-Q4_K_M.gguf", "03b74727a860a56338e042c4420bb3f04b2fec5734175f4cb9fa853daf52b7e8", "qwen.gguf"),
        (FP8, "vae/diffusion_pytorch_model.safetensors", "c3bdf94dc67ec69b30ea9fe1fa8340085679cae64d019f7c7e4a9921f1a7f17a", "vae.safetensors"),
        (FP8, "tokenizer/tokenizer.json", "06b9509352d2af50381ab2247e083b80d32d5c0aba91c272ca9ff729b6a0e523", "tokenizer.json")]),
    "rmbg": ("rmbg-f16.gguf", 0.5, "BRIA RMBG-2.0: non-commercial", [
        (("gobeldan/RMBG-2.0-GGUF", "a86abffedcf10f86d132eea64c75d2eb63b80111"), "RMBG-2.0-F16.gguf", "093734aaf4e5ee3905fa712514c9d8f7c51e851ce6f7491103b7106f30229909", "rmbg.gguf")]),
}


def convert(name, at, out):
    def run(*args):
        subprocess.run(args, check=True)
    tool = lambda script, *args: run(sys.executable, os.path.join(HERE, script), *args)
    if name == "shape":
        tool("convert_gguf.py", at("flito"), out, "--ckpt", at("flito.ckpt"))
    if name == "matte":
        tool("convert_matte.py", at("ben3.safetensors"), out)
    if name == "rmbg":
        tool("convert_matte.py", at("rmbg.gguf"), out)
    if name == "rig":
        tool("convert_rig.py", at("rig.pt"), out)
    if name == "motion":
        tool("convert_motion.py", at("unimate"), at("t5"), out)
    if name == "draw":
        tool("merge_moss_lora.py", at("moss.gguf"), at("lora.safetensors"), at("merged.gguf"))
        run(quantizer(), at("merged.gguf"), at("q4.gguf"))
        os.remove(at("merged.gguf"))
        tool("convert_moss.py", at("q4.gguf"), at("qwen.gguf"), at("vae.safetensors"), at("tokenizer.json"), "2", out)


def quantizer():
    built = os.path.join(HERE, "..", "build", "flito-quantize")
    return shutil.which("flito-quantize") or (built if os.path.exists(built) else None)


def digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(source, path, sha, to):
    if os.path.exists(to): # only ever put there after its check
        return
    os.makedirs(os.path.dirname(to), exist_ok=True)
    part, tries, back = to + ".part", 0, "\r" if sys.stdout.isatty() else ""
    while True:
        have = os.path.getsize(part) if os.path.exists(part) else 0
        request = urllib.request.Request(f"https://huggingface.co/{source[0]}/resolve/{source[1]}/{path}", headers={"User-Agent": "get-models", **({"Range": f"bytes={have}-"} if have else {})})
        try:
            with urllib.request.urlopen(request, timeout=60) as r, open(part, "ab" if r.status == 206 else "wb") as f:
                done = f.tell()
                total, shown = done + int(r.headers.get("Content-Length", 0)), 0
                while block := r.read(1 << 20):
                    f.write(block)
                    done += len(block)
                    if total > 1e6 and (time.time() - shown > (1 if sys.stdout.isatty() else 30) or done == total):
                        shown = time.time()
                        print(f"{back}  {source[0]}/{path}  {done / 1e6:.0f} of {total / 1e6:.0f} MB ", end="" if sys.stdout.isatty() else "\n", flush=True)
            if done >= total:
                break
        except urllib.error.HTTPError as e:
            if e.code == 416: # nothing left to get
                break
            if e.code < 500 and e.code != 429:
                raise SystemExit(f"\n{source[0]}/{path}: {e}")
        except OSError as e:
            print(f"\n  {e}", flush=True)
        tries = tries + 1 if (os.path.getsize(part) if os.path.exists(part) else 0) == have else 0
        if tries == 6:
            raise SystemExit(f"\ngave up on {source[0]}/{path}; run this again to go on from here")
        time.sleep(2 ** tries)
    if back:
        print()
    if digest(part) != sha:
        os.remove(part)
        raise SystemExit(f"{source[0]}/{path} is not the file it should be; deleted. Run this again.")
    os.replace(part, to)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--dir", default="models", help="where the models go")
    p.add_argument("--only", help="some of: " + ",".join(MODELS))
    p.add_argument("--rmbg", action="store_true", help="also RMBG-2.0, a second background remover that keeps more loose hairs")
    p.add_argument("--keep", action="store_true", help="keep the downloads")
    a = p.parse_args()
    wanted = a.only.split(",") if a.only else [n for n in MODELS if n != "rmbg"]
    wanted += ["rmbg"] if a.rmbg and "rmbg" not in wanted else []
    for n in wanted:
        if n not in MODELS:
            p.error(f"no model called {n}")
    os.makedirs(a.dir, exist_ok=True)
    todo = [n for n in wanted if not os.path.exists(os.path.join(a.dir, MODELS[n][0]))]
    for n in wanted:
        print(f"{n:7} {MODELS[n][0]:27} {'have it' if n not in todo else f'{MODELS[n][1]} GB to download':20} {MODELS[n][2]}")
    if "draw" in todo and not quantizer():
        raise SystemExit("the drawing model needs flito-quantize: build it first, or run this in the Docker image")
    free, need = shutil.disk_usage(a.dir).free / 1e9, max([0, *(MODELS[n][1] * 2 + 5 for n in todo)])
    if free < need:
        raise SystemExit(f"{free:.0f} GB free, {need:.0f} needed while converting")
    owner = os.stat(a.dir)
    for n in todo:
        print(f"\n{n}", flush=True)
        work = os.path.join(a.dir, "download", n)
        at, out = lambda name: os.path.join(work, name), os.path.join(a.dir, MODELS[n][0])
        for source, path, sha, to in MODELS[n][3]:
            fetch(source, path, sha, at(to))
        convert(n, at, out + ".new")
        os.replace(out + ".new", out)
        if os.geteuid() == 0: # in a container: leave the file to whoever owns the folder
            os.chown(out, owner.st_uid, owner.st_gid)
        if not a.keep:
            shutil.rmtree(work)
            if not os.listdir(os.path.dirname(work)):
                os.rmdir(os.path.dirname(work))
    print("\nall there")


if __name__ == "__main__":
    main()
