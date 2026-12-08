#!/usr/bin/env python3
"""Capture Q4_K/Q6_K block fixtures from a pinned ggml library.

Both halves come from ggml, so the fixture is entirely external: `quantize_row_q4_K`
turns known floats into blocks, and `dequantize_row_q4_K` turns those same blocks
back into the reference floats this repository must reproduce.

That pairing matters. Generating blocks by hand would test our decoder against our
own idea of the layout, which is precisely the assumption under test. Here the
layout is whatever ggml actually writes.

The K-quant layouts are the error-prone part: a 256-element super-block with 6-bit
sub-block scales and mins packed across shared high bits. A wrong shift can look
almost right on smooth data, so the inputs below deliberately include exact powers
of two, a wide dynamic range, negatives, zeros and a ramp.
"""
import argparse
import ctypes
import hashlib
import json
import pathlib
import struct
import sys

# Elements per super-block for both K formats.
BLOCK = 256

PATTERNS = {
    # Smooth ramp: the easy case, where a scaling error is most likely to hide.
    "ramp": [i / 32.0 - 4.0 for i in range(BLOCK)],
    # Wide dynamic range plus exact powers of two: stresses scale/min unpacking.
    "ranged": [((i % 17) - 8) * (2.0 ** ((i % 7) - 3)) for i in range(BLOCK)],
    # Alternating sign, including zeros, to expose a sign or min-offset mistake.
    "signed": [0.0 if i % 5 == 0 else ((-1) ** i) * (i % 11) / 8.0 for i in range(BLOCK)],
    # Small magnitudes spanning subnormals in FP16 after scaling.
    "tiny": [(i - 128) / 4096.0 for i in range(BLOCK)],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    if sys.byteorder != "little":
        parser.error("raw reference capture requires a little-endian host")

    library = ctypes.CDLL(str(args.library.resolve()))
    args.output.mkdir(parents=True, exist_ok=True)
    report = {
        "reference": "LM Studio 2.86.0 bundled llama.cpp ggml",
        "library": str(args.library.name),
        "library_sha256": hashlib.sha256(args.library.read_bytes()).hexdigest(),
        "block_elements": BLOCK,
        "method": "quantize_row_<fmt> then dequantize_row_<fmt>, both from the pinned library",
        "files": {},
    }

    details = []
    for name, values in PATTERNS.items():
        flattened = ctypes.create_string_buffer(struct.pack(f"<{BLOCK}f", *values), BLOCK * 4)
        for fmt, rows in (("q4_K", 1), ("q6_K", 1)):
            # `_ref` is the scalar reference quantizer. The plain `quantize_q4_K`
            # variant takes an importance matrix and is not what a checkpoint
            # loader reproduces; the reference path is the specification.
            quantize = getattr(library, f"quantize_row_{fmt}_ref")
            quantize.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int64]
            quantize.restype = None
            dequantize = getattr(library, f"dequantize_row_{fmt}")
            dequantize.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
            dequantize.restype = None

            # Block size in bytes is learned from ggml itself rather than hardcoded,
            # so a layout change upstream shows up as a fixture diff, not a crash.
            blck = ctypes.c_int64()
            size_fn = getattr(library, f"ggml_row_size", None)
            block_bytes = None
            if size_fn is not None:
                size_fn.argtypes = [ctypes.c_int, ctypes.c_int64]
                size_fn.restype = ctypes.c_int64
                type_id = 12 if fmt == "q4_K" else 14
                block_bytes = size_fn(type_id, BLOCK)
            if not block_bytes:
                block_bytes = 144 if fmt == "q4_K" else 210

            blocks = ctypes.create_string_buffer(block_bytes * rows)
            quantize(flattened, blocks, BLOCK * rows)

            reference = (ctypes.c_float * (BLOCK * rows))()
            dequantize(blocks, reference, BLOCK * rows)
            ref_bytes = ctypes.string_at(ctypes.addressof(reference), ctypes.sizeof(reference))

            for suffix, content in (("blocks", blocks.raw), ("decoded", ref_bytes)):
                filename = f"{fmt}.{name}.{suffix}.bin"
                (args.output / filename).write_bytes(content)
                report["files"][filename] = dict(
                    bytes=len(content), sha256=hashlib.sha256(content).hexdigest()
                )
            details.append(dict(
                pattern=name, format=fmt, block_bytes=block_bytes,
                source_bytes=hashlib.sha256(struct.pack(f"<{BLOCK}f", *values)).hexdigest(),
            ))

    report["blocks"] = details
    (args.output / "kquant.provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({"block_bytes": {d["format"]: d["block_bytes"] for d in details}}, indent=2))


if __name__ == "__main__":
    main()
