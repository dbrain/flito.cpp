#!/usr/bin/env python3
"""Prompts -> pictures from one text-to-image model -> cut-out and animated model from flito-server, with automatic checks.

  run.py NAME IMAGE_URL FLITO_URL OUT_DIR [--size 512x512] [--args JSON] [--only id,id] [--ways raw,game,rig] [--wrap FILE]

IMAGE_URL: a stable-diffusion.cpp server (POST /v1/images/generations); --args is its sd_cpp_extra_args.
Every prompt runs as typed ("raw") and as Paperworld sends it ("game": the sheet's description and its fixed wrapper, read from
--wrap, paperworld/server/src/prompting.rs), and in a pose made for rigging ("rig": the words as typed, or "look" where those
ask for an action). Pictures that exist are kept. OUT_DIR/results.json is what index.html shows.
"""
import argparse, base64, io, json, os, re, time, urllib.request
import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))


def wrapper(path):
    text = open(path).read()
    def const(name):
        body = re.search(rf'^const {name}: &str = "(.*?)";', text, re.S | re.M).group(1)
        return re.sub(r"\\\n\s*", "", body)
    return f"{const('STAGING')}, {const('REQUIRED')}"


# Asked for when the picture only exists to become a rigged model. Affirmative throughout: without CFG, naming a thing draws it.
POSE = dict(
    person="full body character reference, standing upright in a relaxed A-pose, facing the camera, both arms straight and held out diagonally away from the body, "
           "hands open and empty, legs straight and apart, clear space between arms and torso and between the legs",
    creature="full body creature reference, standing in a calm neutral pose, the whole body seen from the side at a slight angle, every limb straight, apart from the others and clearly visible",
    object="the complete object, upright, seen from the front at a slight angle")
PLAIN = ("the entire subject inside the frame from top to bottom with a wide empty margin all around, a single subject, plain flat light grey studio background, "
         "completely empty and uniform, soft even lighting, crisp outline")


def post(url, data, kind, timeout=900):
    q = urllib.request.Request(url, data, {"Content-Type": kind})
    with urllib.request.urlopen(q, timeout=timeout) as r:
        return r.read()


def picture(url, prompt, size, extra):
    prompt += f"<sd_cpp_extra_args>{json.dumps(extra)}</sd_cpp_extra_args>"
    body = {"prompt": prompt, "n": 1, "size": size, "output_format": "png"}
    t = time.time()
    r = json.loads(post(url + "/v1/images/generations", json.dumps(body).encode(), "application/json"))
    return base64.b64decode(r["data"][0]["b64_json"]), time.time() - t


def pieces(mask):
    """Sizes of the connected parts, largest first"""
    left, out = {tuple(p) for p in np.argwhere(mask)}, []
    while left:
        todo, n = [left.pop()], 0
        while todo:
            y, x = todo.pop()
            n += 1
            for q in ((y + 1, x), (y - 1, x), (y, x + 1), (y, x - 1)):
                if q in left:
                    left.remove(q)
                    todo.append(q)
        out.append(n)
    return sorted(out, reverse=True)


def look(png, cut):
    """What the pipeline needs of a picture: one whole subject on an even background"""
    rgb = np.asarray(Image.open(io.BytesIO(png)).convert("RGB")).astype(np.float32)
    alpha = np.asarray(Image.open(io.BytesIO(cut)).convert("RGBA"))[..., 3]
    solid = alpha > 127
    edge = np.concatenate([solid[:3].ravel(), solid[-3:].ravel(), solid[:, :3].ravel(), solid[:, -3:].ravel()])
    small = np.asarray(Image.fromarray(solid.astype(np.uint8) * 255).resize((128, 128), Image.BOX)) > 127
    parts = pieces(small)
    away = rgb[alpha < 5]
    return dict(coverage=float(solid.mean()), border=float(edge.mean()), subjects=sum(p > 0.05 * parts[0] for p in parts) if parts else 0,
                soft=float(((alpha > 25) & (alpha < 230)).sum() / max(1, solid.sum())),
                background=float(away.std(0).mean()) if len(away) else 255.0)


def model(url, cut):
    b = "flitotest"
    ask = json.dumps({"rig": True, "animations": {"walk": "An object walks forward."}})
    body = (f'--{b}\r\nContent-Disposition: form-data; name="request"\r\n\r\n{ask}\r\n--{b}\r\nContent-Disposition: form-data; name="image"; filename="a.png"\r\n'
            "Content-Type: image/png\r\n\r\n").encode() + cut + f"\r\n--{b}--\r\n".encode()
    j = json.loads(post(url + "/v1/image-to-rig?wait=1", body, f"multipart/form-data; boundary={b}"))
    if j["status"] != "completed":
        return None, {"error": j.get("error", j["status"])}
    with urllib.request.urlopen(url + j["result_url"], timeout=60) as r:
        glb = r.read()
    m = j["metadata"]
    return glb, dict(joints=m.get("joints", 0), animated="animations_skipped" not in m, faces=m["faces"], seconds=m["seconds"])


def verdict(r, kind):
    bad = []
    if r["coverage"] < 0.05: bad.append("nothing cut out")
    if r["border"] > 0.005: bad.append("cropped")
    if r["subjects"] != 1: bad.append(f"{r['subjects']} subjects")
    if r["background"] > 25: bad.append("busy background")
    if "error" in r: bad.append("no 3D model")
    elif kind != "object" and not r["animated"]: bad.append("cannot be animated")
    elif kind == "person" and r["joints"] < 15: bad.append("limbs fused")
    return bad


def main():
    a = argparse.ArgumentParser()
    for n in ("name", "image_url", "flito_url", "out"): a.add_argument(n)
    a.add_argument("--size", default="512x512")
    a.add_argument("--args", default="{}")
    a.add_argument("--only", default="")
    a.add_argument("--ways", default="raw,game,rig")
    a.add_argument("--wrap", default=os.path.join(HERE, "../../../paperworld/server/src/prompting.rs"))
    a = a.parse_args()
    wrap = wrapper(a.wrap)
    folder = os.path.join(a.out, a.name)
    os.makedirs(folder, exist_ok=True)
    listing = os.path.join(a.out, "results.json")
    everything = json.load(open(listing)) if os.path.exists(listing) else {}
    mine = everything.setdefault(a.name, {})
    for p in json.load(open(os.path.join(HERE, "prompts.json"))):
        if a.only and p["id"] not in a.only.split(","):
            continue
        for way in a.ways.split(","):
            key = f"{p['id']}_{way}"
            at = os.path.join(folder, key)
            if key in mine and os.path.exists(at + ".png"):
                continue
            prompt = {"raw": p["raw"], "game": f"{p['sheet']}, {wrap}", "rig": f"{p.get('look', p['raw'])}, {POSE[p['kind']]}, {PLAIN}"}[way]
            png, seconds = picture(a.image_url, prompt, a.size, {"seed": 42, **json.loads(a.args)})
            open(at + ".png", "wb").write(png)
            cut = post(a.flito_url + "/v1/matte", png, "image/png")
            open(at + "_cut.png", "wb").write(cut)
            r = dict(prompt=p["raw"], kind=p["kind"], picture_seconds=seconds, **look(png, cut))
            glb, m = model(a.flito_url, cut)
            r.update(m)
            if glb: open(at + ".glb", "wb").write(glb)
            r["problems"] = verdict(r, p["kind"])
            mine[key] = r
            json.dump(everything, open(listing, "w"), indent=1)
            print(f"{a.name} {key}: {seconds:.1f} s, {', '.join(r['problems']) or 'ok'}", flush=True)
    good = sum(not r["problems"] for r in mine.values())
    print(f"{a.name}: {good} of {len(mine)} usable")


if __name__ == "__main__":
    main()
