"""Reads PyTorch checkpoints (.pt, .ckpt) without PyTorch. Only tensors and plain containers are allowed, so no code in the file runs."""
import collections, pickle, zipfile
import numpy as np

TYPES = {"FloatStorage": np.float32, "HalfStorage": np.float16, "DoubleStorage": np.float64, "LongStorage": np.int64,
         "IntStorage": np.int32, "BoolStorage": np.bool_, "ByteStorage": np.uint8}


def read_torch(path):
    """The saved object, with a numpy array on the file for each tensor."""
    z = zipfile.ZipFile(path)
    pkl, = [n for n in z.namelist() if n.endswith("/data.pkl")]
    folder = pkl[:-len("data.pkl")]
    raw = np.memmap(path, np.uint8, "r")

    def storage(key, dtype):
        info = z.getinfo(f"{folder}data/{key}")
        assert info.compress_type == zipfile.ZIP_STORED, "compressed checkpoint"
        at = info.header_offset
        name, extra = (int.from_bytes(raw[at + i:at + i + 2].tobytes(), "little") for i in (26, 28))
        at += 30 + name + extra
        return raw[at:at + info.file_size].view(dtype)

    def tensor(source, offset, size, stride, *_):
        _, dtype, key, _, _ = source
        x = storage(key, dtype)[offset:]
        if not size:
            return x[:1].reshape(())
        return np.lib.stride_tricks.as_strided(x, size, [s * x.itemsize for s in stride], writeable=False)

    class Reader(pickle.Unpickler):
        def persistent_load(self, p):
            return p

        def find_class(self, module, name):
            if (module, name) == ("collections", "OrderedDict"):
                return collections.OrderedDict
            if (module, name) == ("torch._utils", "_rebuild_tensor_v2"):
                return tensor
            if module == "torch" and name in TYPES:
                return TYPES[name]
            raise pickle.UnpicklingError(f"{path}: {module}.{name} is not allowed")
    return Reader(z.open(pkl)).load()
