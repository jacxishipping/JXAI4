"""Read-only GGUF header probe: architecture, quant histogram, tensor names.

Skips arrays by seeking, never materializing them, so multi-GB files scan in
milliseconds. No writes, no dequantization.
"""
import struct
import sys

# GGUF metadata value types: 0 u8, 1 i8, 2 u16, 3 i16, 4 u32, 5 i32, 6 f32,
# 7 bool, 8 string, 9 array, 10 u64, 11 i64, 12 f64.
SCALAR = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


def read_string(f):
    (n,) = struct.unpack("<Q", f.read(8))
    return f.read(n).decode("utf8", "replace")


def skip_value(f, t):
    """Consume one metadata value. Returns the value only for STRING."""
    if t == 8:
        return read_string(f)
    if t == 9:  # array: element type + count, then skip payload
        (et,) = struct.unpack("<I", f.read(4))
        (n,) = struct.unpack("<Q", f.read(8))
        if et == 8:
            for _ in range(n):
                (ln,) = struct.unpack("<Q", f.read(8))
                f.seek(ln, 1)
        else:
            f.seek(SCALAR[et] * n, 1)
        return None
    f.seek(SCALAR[t], 1)
    return None


GGML_TYPES = {
    0: "F32", 1: "F16", 2: "Q4_0", 3: "Q4_1", 6: "Q5_0", 7: "Q5_1",
    8: "Q8_0", 9: "Q8_1", 10: "Q2_K", 11: "Q3_K", 12: "Q4_K", 13: "Q5_K",
    14: "Q6_K", 15: "Q8_K", 16: "IQ2_XXS", 17: "IQ2_XS", 18: "IQ3_XXS",
    19: "IQ1_S", 20: "IQ4_NL", 21: "IQ3_S", 22: "IQ2_S", 23: "IQ4_XS",
    24: "I8", 25: "I16", 26: "I32", 27: "I64", 28: "F64", 29: "IQ1_M",
    30: "BF16", 34: "TQ1_0", 35: "TQ2_0",
}


def probe(path):
    with open(path, "rb") as f:
        if f.read(4) != b"GGUF":
            return {"error": "not GGUF"}
        (version,) = struct.unpack("<I", f.read(4))
        n_tensors, n_kv = struct.unpack("<QQ", f.read(16))
        arch = None
        for _ in range(n_kv):
            key = read_string(f)
            (t,) = struct.unpack("<I", f.read(4))
            v = skip_value(f, t)
            if key == "general.architecture":
                arch = v
        hist = {}
        names = []
        for _ in range(n_tensors):
            name = read_string(f)
            (n_dims,) = struct.unpack("<I", f.read(4))
            dims = struct.unpack("<%dQ" % n_dims, f.read(8 * n_dims))
            (ttype,) = struct.unpack("<I", f.read(4))
            f.seek(8, 1)  # offset
            label = GGML_TYPES.get(ttype, f"type{ttype}")
            hist[label] = hist.get(label, 0) + 1
            names.append((name, label, dims))
    return {"version": version, "arch": arch, "n_tensors": n_tensors,
            "hist": hist, "names": names}


if __name__ == "__main__":
    for p in sys.argv[1:]:
        r = probe(p)
        print("=" * 70)
        print(p.split("/")[-1])
        if "error" in r:
            print(" ", r["error"])
            continue
        print("  gguf v%d  arch=%s  tensors=%d" % (r["version"], r["arch"], r["n_tensors"]))
        print("  quant histogram:", ", ".join(f"{k}={v}" for k, v in sorted(r["hist"].items())))
