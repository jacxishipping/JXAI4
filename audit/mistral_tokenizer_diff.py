#!/usr/bin/env python3
"""Compare pinned llama.cpp (/tokenize) against HF tokenizers on the Mistral GGUF.

Read-only: talks to a loopback llama-server and loads tokenizer.json. Writes only
its own output JSON. The 4 quoted strings from docs/W2_RESEARCH.md are included
verbatim; the rest is a documented reconstruction (the original corpus was not
retained in the repo).
"""
import argparse
import collections
import json
import pathlib
import urllib.request

# Strings quoted verbatim in docs/W2_RESEARCH.md:288-291 (the known disagreements).
QUOTED = [
    "The quick brown fox",
    "antidisestablishmentarianism",
    "  hello  ",
    "\u2581high",  # literal U+2581 LOW LINE, as written in the brief
]

EDGE = [
    # empty / whitespace
    "", " ", "  ", "\n", "\t", "\n\n", " \t\n ", "\u00a0", "\u2003", "\u3000",
    # leading / trailing space behavior (the crux of the disagreement)
    " hello", "hello ", " hello ", "  hello", "hello  ", "a", " a", "a ", " a ",
    # prefix-space + merge interaction
    "\u2581f", "\u2581fo", "\u2581fox", "fox", "f ox", "f",
    # punctuation / code
    "def f(x):", "fn main() {}", "let x = 1;", "if (a && b) {", "```rust\nfn a()\n```",
    "a,b", "a. b", "1+1=2", "<|im_start|>", "</s>", "[INST]", "[/INST]",
    # numbers
    "123", "1234567890", "3.14159", "-42", "1e-9",
    # English
    "Hello world", "The cat sat on the mat.", "Tokenization is hard.",
    "Supercalifragilistic", "running runners ran",
    # multilingual
    "Bonjour le monde", "Gr\u00fc\u00dfe", "\u3053\u3093\u306b\u3061\u306f\u4e16\u754c",
    "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440", "\u0645\u0631\u062d\u0628\u0627",
    "\u0928\u092e\u0938\u094d\u0924\u0947", "\u4f60\u597d", "\uc548\ub155",
    "\u03b3\u03b5\u03b9\u03b1 \u03c3\u03bf\u03c5",
    # emoji / unusual unicode
    "\U0001f600", "\U0001f680", "\U0001f1eb\U0001f1f7", "\u2764\ufe0f",
    "e\u0301", "\u00e9", "\u4e2d\u6587\U0001f600abc",
    # byte fallback territory
    "\x00", "a\x00b", "\u0080", "\u009f", "\ufffd",
    # realistic chat prompts
    "User: hi\nAssistant:",
    "<s>[INST] What is 2+2? [/INST]",
    "System: You are helpful.\nUser: Hello\nAssistant:",
    "### Instruction:\nSummarize.\n### Response:\n",
    # long-ish
    "word " * 200,
    "The quick brown fox jumps over the lazy dog. " * 12,
    # mixed whitespace + newline + tab
    "a\n\tb", "a  b", "a\tb", "line1\nline2\nline3",
    # tabs and newlines inside words
    "foo\nbar", "foo\tbar",
]


def llama_tokenize(text, url="http://127.0.0.1:18080"):
    body = json.dumps({"content": text, "add_special": False,
                       "parse_special": True}).encode()
    req = urllib.request.Request(url + "/tokenize", data=body,
                                 headers={"Content-Type": "application/json"})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(req, timeout=30) as response:
        return json.loads(response.read())["tokens"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tokenizer", type=pathlib.Path, required=True)
    parser.add_argument("--output", type=pathlib.Path, required=True)
    parser.add_argument("--reference-url", default="http://127.0.0.1:18080")
    args = parser.parse_args()

    from tokenizers import Tokenizer
    hf = Tokenizer.from_file(str(args.tokenizer))

    corpus = QUOTED + EDGE
    results = []
    for text in corpus:
        llama_ids = llama_tokenize(text, args.reference_url)
        hf_ids = hf.encode(text, add_special_tokens=False).ids
        llama_decoded = llama_detokenize if False else None  # placeholder
        results.append({
            "text": text,
            "llama_cpp_ids": llama_ids,
            "hf_tokenizers_ids": hf_ids,
            "agree": llama_ids == hf_ids,
        })

    mismatches = [r for r in results if not r["agree"]]
    summary = {
        "total": len(results),
        "agree": len(results) - len(mismatches),
        "mismatch": len(mismatches),
        "agreement_pct": round(100.0 * (len(results) - len(mismatches)) / len(results), 2),
        "quoted_known_disagreements": {
            "total": len(QUOTED),
            "mismatch": sum(1 for r in results[:len(QUOTED)] if not r["agree"]),
        },
    }
    args.output.write_text(json.dumps({
        "summary": summary,
        "hf_tokenizers_version": __import__("tokenizers").__version__,
        "corpus_provenance": "4 strings quoted from docs/W2_RESEARCH.md:288-291; remainder a documented reconstruction",
        "results": results,
    }, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, indent=2))
    print("\n=== mismatches ===")
    for r in mismatches:
        print(f"{r['text']!r:42} llama={r['llama_cpp_ids']} hf={r['hf_tokenizers_ids']}")


if __name__ == "__main__":
    main()
