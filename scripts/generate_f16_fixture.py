#!/usr/bin/env python3
"""Capture the complete FP16->FP32 reference table from a pinned ggml library.

The BF16 fixture in this repo was captured the same way (`ggml_bf16_to_fp32_row`
over all 65,536 encodings), so F16 qualifies against an independent implementation
rather than against this repository's own arithmetic.

The pinned library here is the ggml build shipped with LM Studio 2.86.0, which
exposes `ggml_fp16_to_fp32_row`. Its sha256 is recorded in provenance so the
fixture can be re-derived and checked.

All 65,536 encodings are captured, including subnormals, signed zero, both
infinities and every NaN payload. Python floats would quiet signalling NaNs, so
the C output buffer is copied as raw bytes.
"""
import argparse
import ctypes
import hashlib
import json
import pathlib
import sys


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--library", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    args = parser.parse_args()

    if sys.byteorder != "little":
        parser.error("raw FP16 reference capture requires a little-endian host")

    library = ctypes.CDLL(str(args.library.resolve()))
    function = library.ggml_fp16_to_fp32_row
    function.argtypes = [ctypes.c_void_p, ctypes.POINTER(ctypes.c_float), ctypes.c_int64]
    function.restype = None

    source = (ctypes.c_uint16 * 65536)(*range(65536))
    output = (ctypes.c_float * 65536)()
    function(source, output, len(output))

    args.output.mkdir(parents=True, exist_ok=True)
    reference = ctypes.string_at(ctypes.addressof(output), ctypes.sizeof(output))
    filename = "f16.decoded.bin"
    (args.output / filename).write_bytes(reference)

    report = dict(
        reference="LM Studio 2.86.0 bundled llama.cpp ggml",
        library=str(args.library.name),
        library_sha256=hashlib.sha256(args.library.read_bytes()).hexdigest(),
        symbol="ggml_fp16_to_fp32_row",
        files={
            filename: dict(
                bytes=len(reference), sha256=hashlib.sha256(reference).hexdigest()
            )
        },
        f16_input="all uint16 encodings in increasing order, including NaN payloads",
    )
    (args.output / "f16.provenance.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report["files"][filename], indent=2))


if __name__ == "__main__":
    main()
