# Changelog

## 3.0.0 — Unreleased

### Breaking: selective `#[non_exhaustive]` on public enums

29 of the 66 public enums present at this change are `#[non_exhaustive]`.
Downstream crates that match one of them exhaustively will no longer compile and
must add a wildcard arm. No enum gained or lost a variant *in this change*;
the inventory is now 68 because P0-4 added two enums afterwards (see below).

The selection is deliberate, not blanket:

| Category | Count | Decision |
|---|---|---|
| Tier-1 extensible (forced open by this release) | 4 | Annotated |
| Tier-2 extensible (documented rule) | 25 | Annotated |
| Error enums | 27 | Remain exhaustive |
| Fixed vocabularies | 10 | Remain exhaustive |
| **Total** | **66** (68 live after P0-4) | **29 annotated, 37 closed** |

Tier 1: `ArchitectureId`, `TokenizerProfile`, `QuantFormat`, `DecoderWeight`.
The inventory, with per-enum justification, is `audit/NON_EXHAUSTIVE_INVENTORY.md`;
regenerate with `scripts/audit_public_enums.py`. The rule is normative in
`docs/API_POLICY.md`.

Error enums stay exhaustive on purpose: they grow often needed, and an
exhaustive error match is a legitimate caller expectation. Annotating them would
break every such caller for little benefit, so they are excluded from 3.0.0.

Runtime behaviour is unchanged. Two dispatch sites that previously relied on
being exhaustive now return a typed error for an unknown enum value instead of
falling through: `rci_kernels::quantized` (unrecognised `QuantFormat`) and
`rci_runtime::registry` (`CatalogueMismatch` / `LlamaLoadError::Unsupported` for
an architecture this build cannot execute). No path panics on an externally
constructible value.

`QuantizationFormat` (`rci-tensor`) is annotated like any other format enum, but
keeps its documented divergence: it deliberately lags `rci-quant::QuantFormat` in
its variants. Do **not** mirror `QuantFormat` variants into it; the two are not
the same enum and must not be kept identical.

Behavioural compatibility is preserved; source compatibility is not. See
`docs/API_POLICY.md` for the migration rule.

### Added: Q4_K and Q6_K K-quant decoding

`rci_quant::QuantFormat` accepts `Q4_K` (GGUF type 12, 144 bytes per 256
elements) and `Q6_K` (type 14, 210 per 256), and `rci_gguf::TensorType` accepts
both. Decoding is bit-identical to the pinned ggml library across the recorded
fixtures, and is reachable through the public `QuantMatrix` API.

This is an additive behaviour change: a checkpoint carrying these types used to
be rejected and now loads. Q4_0/Q8_0 paths are unchanged. The block buffer width
is now format-derived (`block_elements()`, 256 for K super-blocks), so
`QuantMatrix::decode_block` takes `&mut [f32]` instead of `&mut [f32; 32]` and
rejects a mismatched buffer. `Q5_K`, `Q8_K` and the other unimplemented K types
remain explicitly unsupported rather than partially decoded.

## 2.0.0 — Unreleased

- Guarded Q4_0/Q8_0 tiled GEMM dispatch reuses the existing AVX2/NEON packed
  FP32 microkernels. Compressed storage, FP32 activations and scalar references
  remain intact; actual executed kernels and fallback reasons are reported.
- Shared bounded compute contexts parallelize independent projection rows,
  reuse aggregate-capped scratch, join all workers and integrate shared scratch
  reservations into request-pool admission.
- Explicit last/all logits, generation-oriented prefill, zero-copy head reshapes
  and opt-in lifetime-based reusable decoder temporaries preserve owned outputs
  and all-layer cache commit/cancellation behavior.
- Added frozen-corpus preparation, an external unchanged-v1 benchmark adapter,
  alternating native performance collection, decode regression/noise gates,
  controlled self-hosted qualification and fail-closed release verification.
- All workspace crates advance together to 2.0.0; Rust 1.85 and source-only
  distribution remain unchanged. See [migration and defaults](docs/V2.md).
- Block-cache attention fans `(token, head)` rows across workers in
  `online::compute_threaded`, the loop prefill actually executes. Output stays
  bit-identical to the serial path, and `attention_workers` now sizes scratch
  for both attention backends instead of the reference path alone.

This is not an accepted stable release. Controlled Linux x86-64/ARM64 hardware,
the four larger-model identities, exact-source native/safety/API/quality evidence,
the 2x per-platform prefill gate and publication are still required. No historical
v1 evidence is rewritten as a v2 result and no 2x end-to-end claim is made.

## 1.0.0 — 2026-12-04

The first stable source SDK is accepted and published at tag `v1.0.0`, commit
`bac79680ae7049f9cc230726d975fe25ef29f07e`. The original M0–M9 scope is accepted
with the documented support/measurement limits. See the immutable release
qualification bundle and [publication evidence](docs/qualification/v1.0.0-release.json).

- Checked tensor ownership/views, bounded GGUF parsing, memory planning and graph
  execution; scalar reference kernels and guarded x86 AVX2/ARM NEON FP32 dispatch.
- Strict Llama, Qwen2, explicit Mistral SWA and Gemma 3 text adapters, with retained
  F32/Q4_0/Q8_0/BF16 matrices and seven identity-pinned trained artifacts.
- Incremental KV caching, chunked prefill, online attention, deterministic greedy
  generation, qualified Llama SPM/Qwen2 byte-BPE and token-ID model interfaces.
- Concurrent request ownership/cancellation, bounded payload admission with shared
  owner accounting, block-backed KV, worker affinity and optional NUMA policy.
- Reproducible native correctness, numerical/quality, comparison, parser fuzz,
  sanitizer/Miri/race, advisory and same-host performance evidence and CI.
- Apache-2.0 source distribution, compiled SDK guide, public API review/snapshots,
  support/versioning policy and verified deterministic source packaging.

This is a Rust source API, with Rust 1.85.0 and the explicitly recorded Linux
targets/configurations. There is no C ABI or independently published crates.io
package. See [support and limitations](docs/SUPPORT_MATRIX.md) and the
[versioned support contract](docs/SUPPORT_POLICY.md).

### Migration from the provisional workspace

All thirteen crates advance together from provisional 0.1.0 to 1.0.0. The
candidate API review makes no last-minute signature changes; dependencies should
pin the complete source workspace/commit. Catalogue schema 2 renamed
`dimensions.trained_context` to `dimensions.declared_context` before this release:
the GGUF header's context declaration is not evidence of actual training history.
Consumers must check catalogue schema versions. Checkpoint IDs are immutable
identities; new conversions/policies require new IDs and qualification.

Historic slice notes and reports retain their measured versions/hashes. They do
not imply intermediate stable SDK releases or a repeat of every measurement at
the final commit. The final release acceptance bundle must state exact gates,
unchanged-path evidence reuse and every inconclusive/unsupported check.
