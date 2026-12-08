#!/usr/bin/env python3
"""Diagnose WHY llama.cpp and HF tokenizers disagree on the Mistral GGUF.

Read-only. Inspects tokenizer.json's model config and checks, per mismatching
text, whether HF's output is a re-segmentation of the same characters and whether
llama.cpp's pieces exist in the vocabulary.
"""
import json
import pathlib
import sys

TOKENIZER = pathlib.Path(sys.argv[1])
RESULTS = pathlib.Path(sys.argv[2])

data = json.loads(TOKENIZER.read_text())
model = data["model"]
results = json.loads(RESULTS.read_text())

print("=== tokenizer.json model config ===")
print("model.type        :", model.get("type"))
print("byte_fallback     :", model.get("byte_fallback"))
print("unk_token         :", model.get("unk_token"))
print("continuing_subword_prefix:", repr(model.get("continuing_subword_prefix")))
print("merges count      :", len(model.get("merges", [])))
print("vocab size        :", len(model.get("vocab", {})))
print()
print("=== pipeline ===")
for stage in ("normalizer", "pre_tokenizer", "post_processor", "decoder"):
    value = data.get(stage)
    print(f"{stage:16}:", json.dumps(value)[:220] if value else value)
print()

vocab = model["vocab"]
id_to_tok = {v: k for k, v in vocab.items()}

# rank map from merges: "a b" -> rank, or ["a","b"] in newer format
ranks = {}
for rank, merge in enumerate(model.get("merges", [])):
    if isinstance(merge, str):
        left, right = merge.split(" ")
    else:
        left, right = merge
    ranks[(left, right)] = rank

print("=== per-mismatch diagnosis ===")
mismatches = [r for r in results["results"] if not r["agree"]]
for r in mismatches[:12]:
    text = r["text"]
    llama_pieces = [id_to_tok.get(i, f"<{i}>") for i in r["llama_cpp_ids"]]
    hf_pieces = [id_to_tok.get(i, f"<{i}>") for i in r["hf_tokenizers_ids"]]
    # Do both segmentations reconstruct the same raw text?
    llama_joined = "".join(llama_pieces).replace("\u2581", " ")
    hf_joined = "".join(hf_pieces).replace("\u2581", " ")
    print(f"\ntext={text!r}")
    print(f"  llama pieces: {llama_pieces}")
    print(f"  hf pieces   : {hf_pieces}")
    print(f"  llama joins to {llama_joined!r}")
    print(f"  hf joins to    {hf_joined!r}")
    print(f"  same reconstruction: {llama_joined == hf_joined}")
    # Is llama's segmentation reachable by rank-merging?
    for i in range(len(llama_pieces) - 1):
        a, b = llama_pieces[i], llama_pieces[i + 1]
        print(f"    rank({a!r},{b!r}) = {ranks.get((a, b), 'NO MERGE')}")
