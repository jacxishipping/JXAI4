#!/usr/bin/env python3
"""Generate a genuine HF-tokenizer reference fixture for the P0-5A sidecar path.

Every value written here is produced by the real HF `tokenizers` library, not by
this repository's own Rust output and not reconstructed by hand. That is the
distinction P0-5A criterion 5 requires: a fixture may be called `captured` only
when a real reference tool produced it.

Scope note. This trains a small BPE tokenizer with a `Metaspace` pre-tokenizer,
which is the *shape* of Mistral's tokenizer (BPE + SPM-style pre-tokenization)
without pretending to be Mistral's published vocabulary. It therefore validates
the sidecar mechanism and the merge semantics; it does **not** claim real-corpus
Mistral parity, which stays P0-5B.

Usage:
    target/qualification-env/bin/python scripts/generate_hf_tokenizer_fixture.py
"""
import hashlib
import json
import pathlib

import tokenizers
from tokenizers import Tokenizer, models, pre_tokenizers, decoders, trainers

FIXTURES = pathlib.Path(__file__).resolve().parent.parent / "crates/rci-tokenizer/tests/fixtures"
TOKENIZER_JSON = FIXTURES / "hf-bpe-tokenizer.json"
CASES_JSON = FIXTURES / "hf-bpe-cases.json"

CORPUS = [
    "The quick brown fox jumps over the lazy dog.",
    "antidisestablishmentarianism is a very long word.",
    "hello world this is a small training corpus for bpe",
    "the cat sat on the mat and looked at the dog",
    "tokenizers learn merges from repeated character pairs",
    "a bb ccc dddd eeeee ffffff ggggggg",
    "high higher highest low lower lowest",
    "123 456 7890 punctuation, commas; and periods.",
    "the quick brown fox is quick and brown",
    "small corpus small tokens small merges small model",
]

# Test inputs exercise: ordinary words, repeated leading/trailing spaces,
# punctuation, digits, a very long word, and an empty string. They are chosen to
# be encodable by the trained vocabulary so unk handling is not the variable
# under test; a separate Rust test covers unk explicitly.
CASES = [
    "The quick brown fox",
    "hello world",
    "  hello  ",
    "antidisestablishmentarianism",
    "small merges",
    "123 456",
    "punctuation, commas;",
    "the cat sat on the mat",
    "",
    "a bb ccc",
]


def main():
    FIXTURES.mkdir(parents=True, exist_ok=True)

    tokenizer = Tokenizer(models.BPE(unk_token="<unk>"))
    tokenizer.pre_tokenizer = pre_tokenizers.Metaspace(
        replacement="\u2581", prepend_scheme="always", split=True
    )
    tokenizer.decoder = decoders.Metaspace(replacement="\u2581", prepend_scheme="always")

    trainer = trainers.BpeTrainer(
        vocab_size=300,
        special_tokens=["<unk>", "<s>", "</s>"],
        show_progress=False,
        initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
    )
    tokenizer.train_from_iterator(CORPUS, trainer=trainer)
    tokenizer.save(str(TOKENIZER_JSON))

    # Read the saved JSON rather than probing the Python model object: the
    # serialized form is exactly what the Rust side will parse, so these counts
    # describe the artifact under test.
    saved = json.loads(TOKENIZER_JSON.read_text())
    vocab = saved["model"]["vocab"]
    merges = saved["model"]["merges"]

    cases = []
    for text in CASES:
        encoding = tokenizer.encode(text, add_special_tokens=False)
        cases.append(
            {
                "text": text,
                "ids": encoding.ids,
                "pieces": encoding.tokens,
            }
        )

    sha = hashlib.sha256(TOKENIZER_JSON.read_bytes()).hexdigest()
    document = {
        "schema_version": 1,
        "provenance": {
            "kind": "captured",
            "generator": "huggingface/tokenizers",
            "generator_version": tokenizers.__version__,
            "script": "scripts/generate_hf_tokenizer_fixture.py",
            "tokenizer_json_file": TOKENIZER_JSON.name,
            "tokenizer_json_sha256": sha,
            "scope": (
                "Synthetic training corpus producing a BPE+Metaspace tokenizer of "
                "Mistral's shape. Validates the sidecar mechanism and HF merge "
                "semantics. NOT a claim of Mistral real-corpus parity (P0-5B)."
            ),
            "add_special_tokens": False,
        },
        "vocab_size": len(vocab),
        "merge_count": len(merges) if merges is not None else None,
        "cases": cases,
    }
    CASES_JSON.write_text(json.dumps(document, indent=2, ensure_ascii=False) + "\n")

    print(f"tokenizer.json: {TOKENIZER_JSON} sha256={sha}")
    print(f"vocab_size={len(vocab)} merge_count={document['merge_count']}")
    print(f"cases: {len(cases)} -> {CASES_JSON}")
    for c in cases[:4]:
        print(f"  {c['text']!r} -> {c['ids']}")


if __name__ == "__main__":
    main()
