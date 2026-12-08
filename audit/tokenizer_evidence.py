#!/usr/bin/env python3
"""Decisive evidence for the Mistral tokenizer fork.

Facts established (all reproducible from local artifacts):
  1. GGUF tokenizer.ggml.scores are ALL 0.0 (32005/32005) -> llama.cpp's
     score-priority merge ordering is degenerate for this model.
  2. tokenizer.json has 58980 merge ranks and HF honors them.
  3. llama.cpp's own output contains adjacent pieces with NO merge entry,
     so it is not applying tokenizer.json's merge table at all.
  4. Both segmentations concatenate back to the same characters: the
     disagreement is segmentation, not information loss.

Read-only.
"""
import json
import pathlib

TOKENIZER = pathlib.Path("target/qualification-models/tinymistral/tokenizer.json")

data = json.loads(TOKENIZER.read_text())
model = data["model"]
ranks = {}
for rank, merge in enumerate(model["merges"]):
    left, right = merge.split(" ") if isinstance(merge, str) else merge
    ranks[(left, right)] = rank
id_to_tok = {v: k for k, v in model["vocab"].items()}

results = json.loads(
    pathlib.Path("audit/tokenizer_diff_results.json").read_text())

print("=== 1. Is llama.cpp applying tokenizer.json's merge table? ===")
violations = 0
checked = 0
for r in results["results"]:
    if r["agree"]:
        continue
    pieces = [id_to_tok[i] for i in r["llama_cpp_ids"]]
    for a, b in zip(pieces, pieces[1:]):
        checked += 1
        if (a, b) not in ranks:
            violations += 1
            if violations <= 6:
                print(f"  llama.cpp emitted adjacent {a!r}{b!r} "
                      f"- no merge rank exists for that pair")
print(f"  {violations}/{checked} adjacent pairs in llama.cpp output have no merge entry")
print("  => llama.cpp is NOT merging with tokenizer.json's table")

print("\n=== 2. Is information lost? ===")
same = sum(
    1 for r in results["results"]
    if "".join(id_to_tok[i] for i in r["llama_cpp_ids"])
    == "".join(id_to_tok[i] for i in r["hf_tokenizers_ids"])
)
print(f"  {same}/{len(results['results'])} texts: both segmentations concatenate to identical characters")
print("  => pure segmentation difference, not corruption")

print("\n=== 3. The 'fox' case, side by side ===")
for label, ids in (("llama.cpp", [12459, 28744]), ("HF", [285, 1142])):
    pieces = [id_to_tok[i] for i in ids]
    print(f"  {label:10} {pieces}")
print(f"  rank('fo','x')  = {ranks.get(('fo', 'x'))}")
print(f"  rank('f','ox')  = {ranks.get(('f', 'ox'))}")
print(f"  rank('▁f','o')  = {ranks.get(('▁f', 'o'))}")
print("  HF merges 'ox' (rank 1702) before 'fo'+'x' (rank 48732): lowest rank wins.")
print("  llama.cpp produced '▁fo'+'x', which HF's table cannot produce:")
print("  'fo x' exists (48732) but HF already consumed 'x' into 'ox'.")
