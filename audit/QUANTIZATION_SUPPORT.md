# Quantization support

Scope: audit section 10. Read from source, 2026-12-08.

## 1. What exists today

`QuantFormat` - `crates/rci-quant/src/lib.rs:12-17`, **not** `#[non_exhaustive]`:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
/// Retained weight format. F16 and BF16 are floating-point formats, not block
/// quantization, so each stores one element per two bytes with no block scale.
pub enum QuantFormat {
    Q4_0,
    Q8_0,
    F16,
    BF16,
}
```

| Format | GGUF type id | block elements | block bytes | State |
|---|---|---|---|---|
| F32 | (not in enum) | - | - | Supported as the compute/reference precision |
| F16 | 1 | 1 | 2 | **Retained storage** (`:26,29-30,34`) |
| BF16 | 30 | 1 | 2 | **Retained storage** |
| Q4_0 | 2 | 32 | 18 | **Supported** |
| Q8_0 | 8 | 32 | 34 | **Supported** |
| Q4_K | GGUF 12 | 256 per super-block | 144 (`kquant.rs:42`) | Scalar decode in `kquant.rs`, **not integrated into the loader** |
| Q6_K | GGUF 14 | 256 per super-block | 210 (`kquant.rs:44`) | Same |
| INT8 / INT4 (generic) | - | - | - | **Not present** |
| FP8 | - | - | - | **Not present** |
| IQ variants | - | - | - | **Not present** |

The crate-level doc (`crates/rci-quant/src/lib.rs:1-4`) is explicit about the
boundary: weight bytes stay compressed, compute decodes individual blocks
"without full matrix expansion, allocation, SIMD, threads or activation
quantization".

## 2. Storage quantization vs compute precision

This is the distinction that matters, and the codebase already keeps it:

- **Storage quantization**: how weights are retained (`Q4_0`, `Q8_0`, `F16`,
  `BF16`, K-quants).
- **Compute precision**: activations are **FP32**. `docs/V3.md` W3 states this
  directly: "activations stay FP32, so quantized compute is not llama.cpp's
  native quantized-activation arithmetic."

Consequences:
- F16/BF16 are *floating-point storage*, explicitly "not block quantization"
  (`crates/rci-quant/src/lib.rs:13-15`). They have no scale.
- A quantized-activation path is a **separate, opt-in** feature (V3 W3
  deliverable), and must be reported distinctly in `SelectionReport`.

## 3. Per-format evaluation

| Format | Model compat | Numerical accuracy | Memory reduction | Speed | Hardware dep | Kernel | V3.0? |
|---|---|---|---|---|---|---|---|
| F32 | universal | reference | 1x | baseline | none | scalar + AVX2/NEON | **yes** (reference) |
| F16 | common | bit-exact conversion qualified 65,536/65,536 (`docs/F16_QUALIFICATION.md:75`) | 2x vs F32 | UNVERIFIED (not benchmarked) | none | scalar | **yes** (already in) |
| BF16 | common | bit-exact vs expansion | 2x | UNVERIFIED | none | scalar | **yes** (already in) |
| Q4_0 | common | reference fixtures | ~4.5x | UNVERIFIED here | none | AVX2/NEON row dots | **yes** (already in) |
| Q8_0 | common | reference fixtures | ~3.5x | UNVERIFIED here | none | AVX2/NEON row dots | **yes** (already in) |
| Q4_K | very common | scalar decode exists, **not qualified end-to-end** | ~4.5x | UNVERIFIED | none | scalar only | **yes, minimum** |
| Q6_K | common | same | ~6x | UNVERIFIED | none | scalar only | **yes, minimum** |
| INT8/INT4 non-GGUF | ecosystem-specific | - | - | - | - | none | **defer** |
| FP8 | Hopper+ mostly | - | - | - | needs GPU class | none | **defer** |
| IQ2/IQ3/IQ4 | small-model crowd | lossy by design | high | slow on CPU | none | none | **defer** |

Speed cells are `UNVERIFIED`: no benchmark was run in this audit, and the project
rule forbids performance claims without release-build measurements on an idle host.

## 4. Recommendation

**V3.0:** F32, F16, BF16, Q4_0, Q8_0 (already supported) plus **Q4_K and Q6_K**
integrated through the loader with scalar reference oracles and reference
fixtures. This is exactly what `docs/V3.md` W3 proposes and it is the right
minimum: K-quants are the most common contents of published GGUF files.

**Defer:** INT8/INT4 non-GGUF, FP8, IQ variants. Rationale: each adds a distinct
numerical contract with no demonstrated user need, and FP8 additionally depends
on hardware classes this project does not support.

**Ordering constraint:** K-quant loader integration is currently blocked on a
public `DecoderWeight` variant (recorded open TODO) - the decoder exists but the
loader has no way to represent it. Three local Q4_K_M checkpoints still do not
load. Integration is a prerequisite for any end-to-end K-quant claim.

**Never claim** a K-quant is supported because its scalar decoder exists: the
project rule is that no format is accepted until decoding matches trusted
reference fixtures.
