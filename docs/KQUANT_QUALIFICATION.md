# K-quant super-block qualification (Q4_K, Q6_K)

Status: super-block *decoding* is implemented and proven bit-identical to ggml.
Loader wiring is **not** done, and no checkpoint-level or performance claim is
made. Read the "Not done" section before treating this as K-quant support.

## What is implemented

`rci_quant::kquant` decodes one 256-element super-block of Q4_K (144 bytes) or
Q6_K (210 bytes) into 256 `f32` values. It is additive: there is no
`QuantFormat` variant for K-quants, so no existing exhaustive match changes and
the F16 version question recorded in `docs/API_REVIEW.md` is unaffected.

## How it is proven

Every block and every expected float comes from the pinned ggml library
(`libggml-base.so`, LM Studio 2.86.0, sha256 `46df58ba…`). The generator
(`scripts/generate_kquant_fixtures.py`) calls `quantize_row_q4_K_ref` /
`quantize_row_q6_K_ref` to write blocks from known inputs, then
`dequantize_row_q4_K` / `dequantize_row_q6_K` to produce the reference floats.

Using ggml for both halves is the point. Hand-building blocks would test this
decoder against this crate's own idea of the layout — the exact assumption under
test.

Comparison is **bit equality**, not a tolerance. The reference is a short
deterministic sequence of FP32 multiplies and one subtraction on exactly
representable inputs, so a tolerance would conceal reassociation and wrong-shift
defects.

Four input patterns per format: a smooth ramp (where a scaling error is easiest to
hide), a wide dynamic range with exact powers of two, alternating sign with zeros,
and small magnitudes that approach FP16 subnormals after scaling.

## Mutation evidence

The tests were confirmed to fail on defective layouts, not merely to pass on the
correct one:

| Mutation | Result |
|---|---|
| Q6_K sub-block scales read unsigned | 2 tests fail |
| Q4_K nibble half ignored (low nibble for both halves) | 1 test fails |

Both were reverted; the suite passes. This matters because the layouts were
derived by solving each sub-block's scale and min independently against the
reference, and every solution was unique — so a wrong unpacking cannot reproduce
all sixteen six-bit fields.

## Layout facts established here (not assumed)

- Q4_K element `group * 64 + half * 32 + lane`: the **same** 32 bytes serve
  `half == 0` (low nibble) and `half == 1` (high nibble). The second half re-reads
  them rather than advancing by 32 bytes. Treating the bytes as consecutive pairs
  is wrong and fails the ramp case.
- Q4_K pairs `j < 4` take six bits directly from `packed[j]` and `packed[j+4]`;
  pairs `j >= 4` rebuild from a nibble plus two high bits held in a low pair's
  bytes.
- Q6_K sub-block scales at `[192..208)` are **signed** `i8`.
- Q6_K `qh` yields two separate 2-bit fields per output at shifts 0, 2, 4, 6 —
  not one 4-bit value.
- Q6_K scale positions within a half: output offsets 0, 32, 64, 96 use scale
  indices `is_`, `is_+2`, `is_+4`, `is_+6` with `is_ = lane / 16`.

## Not done

- **No loader integration.** The dense loader still rejects K-quant GGUF types,
  so the three local Q4_K_M checkpoints (Codestral-22B, Dolphin3.0-3B, Qwen3-4B)
  do not load. This is the next unit of work and it is larger than F16 was: the
  decode path is built on 32-element blocks while K super-blocks are 256.
- **No `QuantFormat` variant**, therefore no `SelectionReport` format, no kernel
  identifier, and no fallback classification for K-quants.
- **No performance measurement.** Nothing here is claimed fast; there is no SIMD
  path and no runtime dispatch, so no kernel is claimed to be used.
- **No checkpoint-level numerical report.** Decoder correctness is exhaustive over
  the fixture corpus only.
- **Q5_K, Q3_K, Q2_K and the IQ family are not implemented.** They add different
  scale widths and, for IQ, codebooks. Nothing here generalises to them.
- **Q4_K activation quantization** is untouched.
