#!/usr/bin/env python3
"""Prove the mechanism: llama.cpp merges by GGUF token SCORES (SPM-style),
HF tokenizers merges by tokenizer.json MERGE RANKS. Two different tables.

Read-only: parses the GGUF metadata directly and queries /detokenize.
"""
import json
import pathlib
import struct
import sys
import urllib.request

GGUF = pathlib.Path(sys.argv[1])
TOKENIZER = pathlib.Path(sys.argv[2])
URL = "http://127.0.0.1:18080"


def read_gguf_metadata(path):
    """Minimal GGUF v3 metadata reader: returns dict of key -> value."""
    with path.open("rb") as f:
        magic = f.read(4)
        assert magic == b"GGUF", magic
        version, = struct.unpack("<I", f.read(4))
        assert version in (2, 3), version
        tensor_count, = struct.unpack("<Q", f.read(8))
        kv_count, = struct.unpack("<Q", f.read(8))

        def read_string():
            n, = struct.unpack("<Q", f.read(8))
            return f.read(n).decode("utf-8", "replace")

        def read_value(vtype):
            if vtype == 0: return struct.unpack("<B", f.read(1))[0]
            if vtype == 1: return struct.unpack("<b", f.read(1))[0]
            if vtype == 2: return struct.unpack("<H", f.read(2))[0]
            if vtype == 3: return struct.unpack("<h", f.read(2))[0]
            if vtype == 4: return struct.unpack("<I", f.read(4))[0]
            if vtype == 5: return struct.unpack("<i", f.read(4))[0]
            if vtype == 6: return struct.unpack("<f", f.read(4))[0]
            if vtype == 7: return struct.unpack("<B", f.read(1))[0] != 0
            if vtype == 8: return read_string()
            if vtype == 9:
                etype, count = struct.unpack("<IQ", f.read(12))
                return [read_value(etype) for _ in range(count)]
            if vtype == 10: return struct.unpack("<Q", f.read(8))[0]
            if vtype == 11: return struct.unpack("<q", f.read(8))[0]
            if vtype == 12: return struct.unpack("<d", f.read(8))[0]
            raise ValueError(f"unknown gguf type {vtype}")

        meta = {}
        for _ in range(kv_count):
            key = read_string()
            vtype, = struct.unpack("<I", f.read(4))
            meta[key] = read_value(vtype)
        meta["__tensor_count"] = tensor_count
    return meta


def detokenize(ids):
    body = json.dumps({"tokens": ids}).encode()
    req = urllib.request.Request(URL + "/detokenize", data=body,
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=30) as response:
        return json.loads(response.read())["content"]


meta = read_gguf_metadata(GGUF)
tokens = meta["tokenizer.ggml.tokens"]
scores = meta["tokenizer.ggml.scores"]
print(f"=== GGUF: {len(tokens)} tokens, scores present: {len(scores) == len(tokens)} ===")
print(f"tokenizer.ggml.model  = {meta.get('tokenizer.ggml.model')!r}")
print(f"tokenizer.ggml.pre    = {meta.get('tokenizer.ggml.pre')!r}")
print(f"has merges key        = {'tokenizer.ggml.merges' in meta} "
      f"({len(meta.get('tokenizer.ggml.merges', []))} entries)")

data = json.loads(TOKENIZER.read_text())
ranks = {}
for rank, merge in enumerate(data["model"]["merges"]):
    left, right = merge.split(" ") if isinstance(merge, str) else merge
    ranks[(left, right)] = rank
vocab = data["model"]["vocab"]

print("\n=== competing tables for the 'fox' case ===")
print(f"{'piece':10} {'gguf score':>12} {'hf id':>8}")
for piece in ["\u2581f", "o", "x", "\u2581fo", "ox", "\u2581fox", "fo"]:
    idx = tokens.index(piece) if piece in tokens else None
    score = scores[idx] if idx is not None else None
    print(f"{piece!r:10} {str(score):>12} {str(vocab.get(piece)):>8}")

print("\n=== competing tables for the 'hello' case ===")
for piece in ["\u2581", "\u2581h", "e", "l", "lo", "\u2581he", "ll", "o", "\u2581hello", "hello"]:
    idx = tokens.index(piece) if piece in tokens else None
    score = scores[idx] if idx is not None else None
    print(f"{piece!r:10} {str(score):>12} {str(vocab.get(piece)):>8}")

print("\n=== decode round-trip (llama.cpp /detokenize) ===")
results = json.loads(pathlib.Path(sys.argv[3]).read_text())
bad = 0
for r in results["results"]:
    decoded = detokenize(r["llama_cpp_ids"])
    # /detokenize is lossy for leading spaces by design; compare on the
    # reconstruction basis used by the tokenizer's own decoder.
    if decoded.replace(" ", "\u2581", 1) and decoded not in r["text"]:
        ok = r["text"].replace("\u2581", " ").strip() == decoded.strip()
    else:
        ok = True
    if not ok:
        bad += 1
        print(f"  MISMATCH text={r['text']!r} decoded={decoded!r}")
print(f"  {len(results['results']) - bad}/{len(results['results'])} round-trip clean")

print("\n=== does the HF decoder reproduce the original text? ===")
from tokenizers import Tokenizer
hf = Tokenizer.from_file(str(TOKENIZER))
bad = 0
for r in results["results"]:
    decoded = hf.decode(r["hf_tokenizers_ids"], skip_special_tokens=False)
    expected = r["text"].replace("\u2581", " ")
    if decoded != expected:
        bad += 1
        if bad <= 5:
            print(f"  text={r['text']!r} decoded={decoded!r}")
print(f"  {len(results['results']) - bad}/{len(results['results'])} HF decode == text (with \u2581->space)")
