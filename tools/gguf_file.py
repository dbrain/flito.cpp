"""Reading .safetensors and GGUF, and writing GGUF, with numpy only."""
import json, os, struct
import numpy as np

F32, F16 = 0, 1


def read_safetensors(path):
    with open(path, "rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
    data = np.memmap(path, np.uint8, "r", offset=8 + n)
    for name, info in header.items():
        if name == "__metadata__":
            continue
        a, b = info["data_offsets"]
        if info["dtype"] == "F32":
            x = data[a:b].view(np.float32)
        elif info["dtype"] == "F16":
            x = data[a:b].view(np.float16).astype(np.float32)
        elif info["dtype"] == "BF16":
            x = (data[a:b].view(np.uint16).astype(np.uint32) << 16).view(np.float32)
        else:
            raise SystemExit(f"{path}: {name} has unsupported dtype {info['dtype']}")
        yield name, x.reshape(info["shape"])


def read_gguf(path):
    """F32 and F16 tensors as float32, in numpy's order of dimensions."""
    f = open(path, "rb")
    take = lambda fmt: struct.unpack("<" + fmt, f.read(struct.calcsize("<" + fmt)))
    text = lambda: f.read(take("Q")[0]).decode()
    assert f.read(4) == b"GGUF"
    _, tensors, keys = take("IQQ")
    scalar = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}

    def value(t):
        if t == 8:
            return text()
        if t == 9:
            kind, n = take("IQ")
            return [value(kind) for _ in range(n)]
        return take(scalar[t])[0]
    meta = {}
    for _ in range(keys):
        k = text()
        meta[k] = value(take("I")[0])
    info = []
    for _ in range(tensors):
        name = text()
        shape = take(f"{take('I')[0]}Q")
        info.append((name, shape[::-1], *take("IQ")))
    align = meta.get("general.alignment", 32)
    start = -(-f.tell() // align) * align
    data = np.memmap(path, np.uint8, "r")
    out = {}
    for name, shape, kind, at in info:
        if kind in (0, 1):
            t = np.float16 if kind else np.float32
            out[name] = data[start + at:start + at + int(np.prod(shape)) * t().itemsize].view(t).reshape(shape).astype(np.float32)
    return out


def string(s):
    b = s.encode()
    return struct.pack("<Q", len(b)) + b


def kv(key, v):
    if isinstance(v, bool):
        return string(key) + struct.pack("<IB", 7, v)
    if isinstance(v, int):
        return string(key) + struct.pack("<Ii", 5, v)
    if isinstance(v, float):
        return string(key) + struct.pack("<If", 6, v)
    if isinstance(v, str):
        return string(key) + struct.pack("<I", 8) + string(v)
    if isinstance(v, list) and v and all(isinstance(i, int) for i in v):
        return string(key) + struct.pack("<IIQ", 9, 5, len(v)) + struct.pack(f"<{len(v)}i", *v)
    if isinstance(v, list) and v and all(isinstance(i, str) for i in v):
        return string(key) + struct.pack("<IIQ", 9, 8, len(v)) + b"".join(map(string, v))
    return None


def write_gguf(path, meta, tensors):
    """meta: kv() results. tensors: (name, F32 or F16, data in storage order, numpy shape to declare)."""
    for name, kind, x, _ in tensors:
        assert len(name) < 64, f"name too long for ggml: {name}"
        assert np.isfinite(x).all(), f"non-finite values in {name}"
        assert kind == F32 or np.abs(x).max() < 65504, f"{name} overflows f16"
    offset, info = 0, b""
    for name, kind, x, shape in tensors:
        info += string(name) + struct.pack("<I", len(shape)) + struct.pack(f"<{len(shape)}Q", *shape[::-1]) + struct.pack("<IQ", kind, offset)
        offset += -(-x.size * (2 if kind == F16 else 4) // 32) * 32
    head = b"GGUF" + struct.pack("<IQQ", 3, len(tensors), len(meta)) + b"".join(meta) + info
    with open(path + ".tmp", "wb") as f:
        f.write(head + b"\0" * (-len(head) % 32))
        for _, kind, x, _ in tensors:
            b = np.ascontiguousarray(x, np.float16 if kind == F16 else np.float32).tobytes()
            f.write(b + b"\0" * (-len(b) % 32))
    os.replace(path + ".tmp", path)
    print(f"{path}: {len(tensors)} tensors, {offset / 2**20:.0f} MiB")

