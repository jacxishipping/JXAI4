# Fuzz campaign

Four libFuzzer targets cover the untrusted-input surfaces: the GGUF directory
reader, the tokenizer, retained quantized weight decoding, and the dense model
loader. `cargo-fuzz 0.13.1`; the harness lives outside the workspace so libFuzzer
and its native build dependencies stay out of the inference lockfile, the normal
build and the MSRV.

## Running

```sh
python3 scripts/generate_fuzz_corpus.py      # seed corpus (gitignored)
cd fuzz
cargo +nightly fuzz run gguf      -- -max_total_time=300
cargo +nightly fuzz run tokenizer -- -max_total_time=300
cargo +nightly fuzz run quant     -- -max_total_time=300
cargo +nightly fuzz run loader    -- -max_total_time=300
```

If crates.io returns 403 while resolving, the environment proxy is intercepting
the request; clear it for the run:

```sh
env -u HTTPS_PROXY -u HTTP_PROXY cargo +nightly fuzz run tokenizer -- -max_total_time=300
```

## Targets

| Target | Surface | Invariants asserted |
|---|---|---|
| `gguf` | `GgufInfo::read` | Version is 2 or 3; alignment is a nonzero multiple of 8; every tensor range is inside the file and non-overlapping; byte length equals the block arithmetic for its type; a reparse through a reader that fails any payload read still succeeds |
| `tokenizer` | `ByteTokenizer` encode/decode | No out-of-vocabulary ID from `encode`; the round-trip reproduces the input byte-exactly; arbitrary IDs decode without panicking; specials never panic |
| `quant` | `QuantMatrix`, K-quant block decoders | A validated row's payload length matches the format's row arithmetic; out-of-range rows are errors not slice panics; K-quant decoders are total over exactly-sized blocks |
| `loader` | `load_llama` | No input panics; a successful load stays inside `max_weight_bytes`; loaded special IDs fall inside the vocabulary |

The `gguf` target additionally proves directory parsing never touches a tensor
payload, by re-reading through a `Read` impl that asserts if the parser consumes
any byte at or past the aligned data origin.

## Seeds matter more than run count

`/fuzz/corpus/` is gitignored because the fuzzer rewrites it, so
`scripts/generate_fuzz_corpus.py` regenerates the seeds. This is not tidiness. A
loader campaign seeded with an empty corpus, or with a metadata-only GGUF, only
ever exercises the rejection path, and the budget assertion in the success branch
is then dead code that a green campaign quietly reports as passing.

The loader seed is a complete 12 KB loadable llama checkpoint, produced by the
same synthetic-transformer builder the loader tests use, so it carries the full
per-layer tensor graph `load_llama` requires. Confirmed to load successfully
(`retained=10816` bytes against a 1 MiB budget) before being adopted as a seed.

## The harnesses are proven able to fail

A fuzz target that has never reported a failure is not evidence of anything until
it is shown that it can. Each target was mutation-tested against a deliberately
introduced defect, and each detected it:

| Target | Mutation | Result |
|---|---|---|
| `tokenizer` | decode emits each byte with `+1` | `round-trip is not lossless` |
| `quant` | `row_payload` bounds check removed | slice panic at the out-of-range row |
| `loader` | `retained_payload_bytes` overstated 1000x | `retained more than the declared weight budget` |

The loader mutation initially needed two corrections to become meaningful, and
both are worth recording because they are the same trap twice:

1. Removing the directory-sum budget filter did not fail, because that filter is
   fail-fast and the per-tensor `remaining` check still enforces the invariant.
   The mutation was in the wrong place, not the invariant absent.
2. Overstating retained size by 8x did not fail either: 10,816 × 8 = 86 KB is
   still under the 1 MiB budget. A mutation must actually cross the boundary it
   claims to test.

## Campaign results

No crash in any target on the committed seeds:

| Target | Runs | Time |
|---|---:|---:|
| `gguf` | 4,536,459 | 46 s |
| `tokenizer` | 6,858,083 | 46 s |
| `quant` | 6,452,812 | 46 s |
| `loader` | 242,997 | 46 s |

The loader executes far fewer iterations per second because each input that
parses far enough performs real weight allocation and decoding. Its lower run
count is not lower coverage in the input space that matters.

These are bounded campaigns, not a termination proof. They say no crash was found
in roughly 18 million executions across these surfaces; they do not say the
surfaces are free of defects. Coverage guidance from libFuzzer is unmeasured for
every target except the block-count tables it prints, so no coverage percentage
is claimed.

## Reproducing

Artifacts land in `fuzz/artifacts/<target>/`. A crash file replays with:

```sh
cargo +nightly fuzz run <target> fuzz/artifacts/<target>/<crash-file> -- -runs=1
```
