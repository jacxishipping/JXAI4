# Retained F16 matrices

`load_llama` accepts little-endian GGUF F16 (type 1) embeddings and projection
matrices, mixed with F32/Q4_0/Q8_0/BF16 matrices. Normalization vectors must be
F32; F16 norms, K-quants, IQ variants and unsupported architectures remain
explicit errors. `load_llama_f32` still rejects F16.

F16 payloads retain two bytes per value, with no full FP32 matrix expansion.
Rows can have any width: unlike the 32-element block formats there is no width
constraint, so odd FFN widths are ordinary input rather than a special case.
GPUs are not involved and no throughput claim is made.

## Why this format was the next one

F16 is the only remaining GGUF format that needs no new numerics. GGUF type 1 is
a plain IEEE binary16 element, and this workspace already contained
`half_to_f32` as the scale decoder for Q4_0/Q8_0 blocks. Decoding an F16 matrix is
therefore the *existing* exact widening applied per element instead of per block
scale, which is why F16 could be added without touching any arithmetic.

K-quants and IQ variants are a genuinely different job (block layouts, nested
scales, min/max corrections) and are **not** covered by this slice.

## The reference is external, not this repository

Correctness is checked against ggml, not against our own output. A test asserting
that our decoder agrees with itself proves only that the code is unchanged.

`scripts/generate_f16_fixture.py` calls the pinned library's
`ggml_fp16_to_fp32_row` over **all 65,536** binary16 encodings and stores the raw
C output buffer. Copying C memory directly matters: routing NaNs through Python
floats would quiet them and hide the exact class of bug described below.

| Field | Value |
|---|---|
| Reference implementation | LM Studio 2.86.0 bundled llama.cpp ggml |
| Symbol | `ggml_fp16_to_fp32_row` |
| `f16.decoded.bin` sha256 | `b636c5716ff84d972782faf02d0194cb8951526bea4cc487082feb47b1860ddf` |
| Encodings covered | 65,536 (all), including subnormals, ±0, ±inf, every NaN payload |

## The bug the oracle found

The first run failed at encoding `0x7c01`. That is a **signalling** NaN: exponent
31, non-zero fraction, quiet bit clear.

Our widening passed the payload straight through, producing `0x7f802000` — a
binary32 signalling NaN. ggml produced `0x7fc02000`, with bit 22 set: a *quiet*
NaN. Exactly 1,022 encodings differed, and all of them were signalling NaNs.

This is a real defect, not a fixture quirk:

- IEEE 754 conversion of an sNaN is required to deliver a quiet NaN with the
  payload preserved; propagating a signalling NaN into f32 makes every subsequent
  operation raise `FE_INVALID` and re-quiet it at an unpredictable point.
- Hardware conversion (`vcvtph2ps`) and ggml's table both set the quiet bit, so
  the software path disagreed with the hardware path it is meant to match.

Because the same `half()` function decodes Q4_0/Q8_0 **block scales**, this was
also latent there for any checkpoint whose scale was an sNaN pattern. The fix
sets the quiet bit only for exponent-31 non-zero-fraction encodings, so every
other encoding is bit-unchanged, and the previous `half_special_values_and_boundaries`
expectations still hold.

Had the test compared against our own output, this would have shipped.

## Verification

```
cargo test -p rci-quant --locked        # 6 F16 tests, 5 BF16, 5 block-format
cargo test --workspace --features rci-bench/v2 --locked
```

| Check | Result |
|---|---|
| All 65,536 encodings vs pinned ggml table | identical, bit for bit |
| Finite encodings accepted | 63,488 (65,536 − 2,048 non-finite) |
| Non-finite encodings rejected | 2,048, as `NonFiniteWeight` |
| F16 vs BF16 encoding differentiation | `0x3c00` ⇒ 1.0 (F16) vs 0.0078125 (BF16) |
| Odd-width GEMV/GEMM/embedding vs expanded reference | exact |
| `decode_block` on a scalar-float format | rejected, not silently misread |

## What is not claimed

- No checkpoint-level F16 qualification report exists yet. The BF16 slice has one
  ([stories260k-bf16](qualification/stories260k-bf16.json)); F16 has exhaustive
  decoder coverage and synthetic loader coverage but no derived full-model
  measurement.
- No quantization-quality statement: F16 is a storage narrowing, and its error
  relative to F32 is a property of FP16, not of this decoder.
- No performance claim of any kind. The format takes the scalar storage-fallback
  path and reports `scalar.f16.gemm` with `Fallback::StorageFormat`.
