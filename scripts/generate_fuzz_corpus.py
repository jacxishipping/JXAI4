#!/usr/bin/env python3
"""Emit the seed corpus for the fuzz targets under `fuzz/corpus/`.

The corpus directory is gitignored: it is mutable working state that the fuzzer
rewrites as it explores. The seeds it starts from are not arbitrary, though. A
directory-only GGUF does not exercise the loader's success path, so a loader
campaign seeded with random bytes or even a metadata-only file would only ever
prove that malformed input is rejected. It would silently never check that a
loaded model stays inside its weight budget.

That is the defect this script exists to prevent. It writes:

  loader/minimal.gguf  A complete, loadable llama checkpoint. Generated from the
                       same synthetic transformer the loader tests use, so it has
                       the full tensor graph the loader requires. Small enough for
                       the campaign cap and small enough that an asserted budget
                       can be exceeded by a mutation.
  tokenizer/*          Boundary cases: empty, ASCII, multibyte and the UTF-8
                       encoding-width transitions.
  quant/*              One full Q4_K and one Q6_K super-block.

The loader seed is derived from test-only support code, so the authoritative
generation path is the cargo test runner rather than this script. Running this
script reproduces the tokenizer and quant seeds directly and re-runs that test to
produce the loader seed.

Usage:
    python3 scripts/generate_fuzz_corpus.py
"""

from __future__ import annotations

import pathlib
import subprocess
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
CORPUS = ROOT / "fuzz" / "corpus"

# A valid but minimal llama checkpoint is not trivially hand-assembled: the
# loader requires the whole per-layer tensor graph, and a file missing one name
# is rejected at Tensor(name) rather than loaded. Rather than duplicate that
# structure here and let it drift from the loader, reuse the support builder the
# loader tests already trust.
LOADER_SEED_TEST = """\
#[path = "support/gguf.rs"]
mod gguf;
#[path = "../examples/support/transformer.rs"]
mod transformer;

#[test]
fn emit_fuzz_seed() {
    let f = transformer::fixture(4, 2, 4, 9, 2, vec![1, 4, 2]).unwrap();
    let file = gguf::File::from_weights(4, 2, 4, 9, 2, &f.inputs);
    let (bytes, _) = file.bytes();
    let out = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../fuzz/corpus/loader/minimal.gguf");
    std::fs::write(&out, &bytes).unwrap();
    println!("{} bytes", bytes.len());
}
"""

TOKENIZER_SEEDS = {
    # Empty input is the first boundary every tokenizer mishandles.
    "empty": b"",
    "ascii": b"hello world",
    # Multibyte must not be split across token boundaries.
    "multibyte": "héllo 🌍 日本語".encode(),
    # The four UTF-8 encoding-width transitions.
    "boundary": "\u007f\u0080\u07ff\u0800\uffff".encode(),
}


def write_loader_seed() -> None:
    destination = CORPUS / "loader" / "minimal.gguf"
    destination.parent.mkdir(parents=True, exist_ok=True)
    test_file = ROOT / "crates" / "rci-runtime" / "tests" / "emit_fuzz_seed.rs"
    test_file.write_text(LOADER_SEED_TEST)
    try:
        result = subprocess.run(
            [
                "cargo",
                "test",
                "--test",
                "emit_fuzz_seed",
                "--",
                "--nocapture",
            ],
            cwd=ROOT,
            env={
                **__import__("os").environ,
                "HTTPS_PROXY": "",
                "HTTP_PROXY": "",
                "https_proxy": "",
                "http_proxy": "",
            },
            capture_output=True,
            text=True,
        )
        if result.returncode != 0:
            sys.stderr.write(result.stdout + result.stderr)
            raise SystemExit("could not generate the loader seed")
        print(f"loader seed: {destination.stat().st_size} bytes")
    finally:
        # Never leave the temporary test behind; it is generation scaffolding,
        # not part of the suite.
        test_file.unlink(missing_ok=True)


def write_simple_seeds() -> None:
    for name, payload in TOKENIZER_SEEDS.items():
        target = CORPUS / "tokenizer" / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(payload)
    print(f"tokenizer seeds: {len(TOKENIZER_SEEDS)}")
    # Exactly one super-block each. The decoders index a fixed 256-element
    # output, so a full-size block is the meaningful unit; a shorter slice would
    # be rejected before the interesting indexing.
    for format_name, size in [("q4k", 144), ("q6k", 210)]:
        target = CORPUS / "quant" / format_name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(bytes(index % 256 for index in range(size)))
    print("quant seeds: 2")


def main() -> None:
    write_simple_seeds()
    write_loader_seed()


if __name__ == "__main__":
    main()
