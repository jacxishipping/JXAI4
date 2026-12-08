# V3 W1 status: generation and sampling

**Scope:** W1 only, per the
[V3 plan](V3.md#w1---generation-and-sampling) and the 2026-12-08 decision
recorded in that file. No other workstream is started.

**State:** W1 deliverables are implemented and locally verified for both
targets. This is not a release, not a V2 gate, and not evidence that V3 is
otherwise underway.

## Deliverables

| Deliverable | Where | Status |
| --- | --- | --- |
| Sampling policies (temperature, top-k, top-p, min-p, repetition penalty) with documented tie-breaking and a pure-logits function | `crates/rci-runtime/src/sampling.rs` | Done |
| Seeded, platform-independent RNG contract | `crates/rci-runtime/src/sampling.rs` (`Rng`) | Done |
| Multi-EOS and stop-sequence handling | `crates/rci-runtime/src/streaming.rs` | Done |
| Incremental detokenization with UTF-8 boundary safety | `crates/rci-runtime/src/streaming.rs` (`IncrementalDetokenizer`) | Done |
| Streaming callback that does not retain the full sequence | `crates/rci-runtime/src/streaming.rs` (`TokenStream`) | Done |

Tests: `crates/rci-runtime/tests/sampling.rs` (14) and
`crates/rci-runtime/tests/streaming.rs` (17).

## Reproducibility contract, as implemented

The same `(logits, policy, seed)` returns the same token ID on x86-64 and
AArch64. That claim is only defensible because of what the code avoids:

- **No libm.** `f32::exp` is a platform binding and its last bits differ between
  targets, so softmax uses `exp_neg`, a range-reduced polynomial built from
  IEEE-exact `+ - * /` only. `2^k` is built from the exponent field, not `powi`,
  which can lower to a libm `powif`.
- **No FMA contraction.** No `mul_add` and no `fma`, so a target that fuses
  multiply-add cannot silently diverge.
- **Explicit PCG32.** The generator is `Rng` (PCG-XSH-RR 64/32) using wrapping
  integer arithmetic, checked against the published reference vector for
  `srand(42, 54)`: `0xa15c02b7 0x7b47f409 0xba1d3330 0x83d2f293 0xbfa4784b
  0xcbed606e`. It is not a transitive dependency whose version could drift.
- **Exact uniform draws.** `next_unit_f32` produces `2^-24`-spaced values that
  are all exactly representable; bounded draws use rejection sampling rather
  than modulo.
- **Total tie-breaking.** Ties resolve to the lowest token ID everywhere.

## Cross-target equality, measured

The claim was verified by running the same source on both targets, not only
argued from the arithmetic constraints.

`crates/rci-runtime/examples/w1_vectors.rs` is a golden-vector probe. It prints
the PCG32 stream words, `exp_neg` results as raw `f32` bit patterns (the place a
libm substitution would betray itself), and the selected token plus surviving
candidate count for a 6-row logits corpus crossed with 6 policies over 32 seeds
each (1,152 selections).

The probe was built for `x86_64-unknown-linux-gnu` and for
`aarch64-unknown-linux-gnu`, the AArch64 binary executed under `qemu-aarch64`
with `QEMU_LD_PREFIX=/usr/aarch64-linux-gnu`, and the two outputs diffed:

```
47c275114f42c23626ae92a6459760faafaccb93c0c51d3bc6dbf8c4e021f4cf  vec_x86.txt
47c275114f42c23626ae92a6459760faafaccb93c0c51d3bc6dbf8c4e021f4cf  vec_arm.txt
```

Byte-identical. In addition, the full W1 test suites (14 sampling, 17 streaming,
31 total) were built for AArch64 and executed under QEMU, all passing.

Reproduce with:

```sh
# host dependencies: gcc-aarch64-linux-gnu, libc6-arm64-cross, qemu-aarch64
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc

cargo run -q -p rci-runtime --example w1_vectors --locked > vec_x86.txt
cargo build -q -p rci-runtime --example w1_vectors \
  --target aarch64-unknown-linux-gnu --locked
QEMU_LD_PREFIX=/usr/aarch64-linux-gnu \
  qemu-aarch64 target/aarch64-unknown-linux-gnu/debug/examples/w1_vectors > vec_arm.txt
diff vec_x86.txt vec_arm.txt   # must print nothing

cargo test -p rci-runtime --test sampling --test streaming \
  --target aarch64-unknown-linux-gnu --locked
```

What this establishes: the *selection arithmetic* is target-independent, which
is the part W1 owns. What it does not establish: that a real QEMU-free AArch64
host producing logits from real kernels agrees, since logits are an input here
and identical logits are assumed. Kernel-level logit determinism is V2's
separate problem.

## Statistical bound, pre-registered

Recorded before measurement, in the test file, and not tuned afterwards:

- Two equal weights at temperature 1.0: the 100,000-draw share of token 0 must
  lie within **2% of 0.5**.
- Weights `exp(0)` and `exp(-4)` (so `p ≈ 0.982`): the 50,000-draw high-score
  share must lie in **[0.975, 0.990]**.

Both pass. A uniform draw over five buckets must give every bucket more than
8,000 of 50,000 draws.

## Greedy behaviour is unchanged

`crates/rci-runtime/src/generation.rs` is not modified by W1. Sampling lives in a
new module and is reached only when a caller asks for it. Two tests pin the
interaction:

- `temperature_zero_matches_greedy_and_ignores_seed` asserts temperature `0.0`
  reproduces `greedy_token` for the whole fixed corpus under four seeds, and that
  the seed cannot affect it.
- `top_k_one_collapses_to_argmax` does the same for `top_k = 1`.

## Prefill logits are not touched

`sample_token` takes `&[f32]` and `sampling_does_not_mutate_input_logits`
asserts the slice is byte-identical after a call with a non-empty repetition
window. No sampling path writes to a decoder or a tensor.

## Stop and EOS semantics

- Multi-EOS: any token in `StopCriteria::eos_tokens` halts generation and is
  never emitted as text.
- Stop sequences are matched on **decoded text**, so a sequence may span several
  tokens or begin mid-token.
- The earliest match wins; on a tie the lowest sequence index wins.
- Whether the matched stop text is emitted is **explicit**
  (`emit_stop_text`), preserving the existing 2.0.0 rule that a stop token's
  inclusion in output is never implied. The default withholds it.
- A partial prefix that never completes is emitted rather than swallowed
  (`partial_stop_sequence_that_never_completes_is_emitted`).
- An empty stop sequence is rejected, because it would match immediately and
  forever.

Withholding is exact rather than retractive: the driver holds
`longest_stop_sequence - 1` bytes of lookahead, so when a match fires the unseen
tail is dropped instead of being retracted from a caller that already saw it.

## Incremental UTF-8 safety

`IncrementalDetokenizer` buffers raw bytes and emits only complete codepoints.
A 4-byte emoji split across four one-byte tokens yields empty strings until the
final byte, then the whole character. A trailing truncated codepoint at end of
stream is reported as `StreamError::InvalidUtf8`, not silently dropped, because
that indicates a broken tokenizer.

This is what removes the old caveat that decoded bytes "may require an
application's incremental UTF-8 handling".

## Streaming does not retain the sequence

`TokenStream` returns one chunk per step, replaced on each call, and keeps only
bounded buffers: the current byte remainder (at most 3 bytes), the lookahead tail
(at most `window - 1` bytes), and an emitted *byte count*, not the text.
`streaming_does_not_retain_the_full_sequence` runs 5,000 tokens and asserts the
lookahead stays `<= 4` and that emitted plus lookahead equals total produced.

## Public API review

W1 adds public surface and removes none, so the closed-inventory gate fired as
designed. The reviewed diff:

- `x86_64-unknown-linux-gnu/rci-runtime.txt`: +167 lines, -0
- `aarch64-unknown-linux-gnu/rci-runtime.txt`: +167 lines, -0
- All 167 additions are `rci_runtime::sampling` (78) and
  `rci_runtime::streaming` (114) members. Nothing outside those two modules
  changed.
- `checkpoint-identities.json` is byte-identical, confirming no public identity
  moved.
- `report.json` `rustdoc_json_sha256` moved for eight unrelated crates while
  their reviewable `snapshot_sha256` stayed identical. That is environmental
  rustdoc-JSON noise (the JSON embeds absolute build paths), not an API change.
  `rust_source_sha256` also changed, correctly, because source was added.

Version: the reviewed diff contains no breaking change, so the versioning rule
does not trigger `3.0.0`. The workspace stays `2.0.0`.

## Known limits

- **Cross-target equality was measured under emulation, not on real AArch64
  hardware.** The golden-vector comparison above used `qemu-aarch64`, which is a
  correct instruction-set emulation but not a physical AArch64 host. Results are
  byte-identical; a repeat on real hardware would remove the emulation caveat.
- **The reproducibility contract covers selection, not the model.** Identical
  logits are assumed. Making two different kernels produce identical logits is
  the separate, larger problem V2's determinism work addresses.
- **`TokenStream` decodes one token at a time.** That is correct for a
  byte-oriented vocabulary and for any tokenizer whose tokens decode to whole
  UTF-8, but a tokenizer whose single token decodes to invalid UTF-8 without
  being a byte is reported as `UnknownToken` rather than guessed at.
- **No sampling was run against a real checkpoint.** Qualification model files
  exist under `target/qualification-models/`, but the sampling tests are synthetic
  and deterministic by design; a real-checkpoint sampling run is not claimed.
- **Fuzz campaigns are bounded, not exhaustive.** Four targets cover the GGUF
  directory, tokenizer, quantized row decoding and the dense loader, at roughly
  18 million executions with no crash. Each target was mutation-tested and each
  detected its planted defect. This is not a termination proof and no coverage
  percentage is claimed; see [FUZZING.md](FUZZING.md).
- **Three of the five missing V3 gates are now produced.** `parser_fuzz`,
  `tokenizer_fuzz` and `quant_decode_fuzz` have targets. They are not yet
  long-running campaigns: the numbers above come from single-minute runs.

## Verification performed on this host

Every command below was run after the change, on Ubuntu 26.10, Rust 1.85.0:

- `cargo fmt --all --check` - clean
- `cargo check --workspace --all-targets --features rci-bench/v2 --locked` - ok
- `cargo clippy --workspace --all-targets --features rci-bench/v2 --locked -- -D warnings` - ok
- `cargo test --workspace --features rci-bench/v2 --locked` - all suites pass, 0 failed
- `python3 -m unittest discover -s scripts -p 'test_*.py'` - 70 tests OK
- `cargo +nightly fuzz run {gguf,tokenizer,quant,loader}` - no crash, all targets
  mutation-tested and shown able to fail
- `cargo bench -p rci-bench --bench scalar --locked -- --test` - Success
- `cargo build --workspace --release --features rci-bench/v2 --locked` - ok
- `RUSTDOCFLAGS=-D warnings cargo doc --workspace --no-deps --locked` - ok
- `scripts/public_api_snapshot.py --check docs/api-v2` - ok, both targets

The API renderer was built in an `ubuntu:24.04` container with `rustup 1.85.0`
and `cargo-public-api 0.44.2 --locked`, matching CI, because the host's OpenSSL
4.0.3 is newer than `openssl-sys 0.9.88` accepts.
