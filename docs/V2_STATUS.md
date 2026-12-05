# V2 implementation and acceptance status

## Implemented

- Typed Q4_0/Q8_0 projection dispatch with scalar fallback and guarded AVX2/NEON
  packed microkernels, preserving FP32 activations and compressed model storage.
- Shared scoped compute contexts with bounded threads, aggregate scratch limits,
  per-partition reporting and request-pool owner-deduplicated admission.
- Final/all-row logits APIs, final-row generation-oriented prefill, zero-copy
  owned head reshapes and opt-in reusable lifetime-based decoder temporaries.
- Kernel/runtime/executor/admission tests, synthetic microbenchmark, external
  unchanged-v1 adapter, frozen-corpus tooling and alternating native collection.
- Per-platform 2x prefill, decode-regression, numerical/provenance/noise gates;
  native manual workflow and fail-closed source-bound release verifier.
- Coordinated unreleased 2.0.0 versions and migration/qualification documentation.
- Reviewed Linux-generated API snapshots for both targets, explicit historical
  repository selection (including imported-root regression screens), and a
  repository guard preventing accidental reuse of the v1 publisher.
- Manual v2 preparation/publication tooling that rechecks complete evidence,
  preserves existing tags/assets, and verifies downloads before and after publish.

## Pending acceptance — not implied by implementation

- Native controlled Linux hosts for both architectures and real ARM64 execution.
- Exact Qwen2.5 1.5B/7B conversion provenance, corpus freeze and strict/native/
  reference/quality qualification for all four new artifact identities.
- The eight-case per-platform headline matrix, 2x gates, decode guardrails,
  all-row/scalar ablations, thread scaling and matched optimized llama.cpp runs.
- Exact-candidate native trained-checkpoint, sanitizer/Miri/race, fuzz,
  dependency, API-v2 comparison and deterministic source/release evidence.
- Accepted release publication and downloaded public checksum verification.

See [V2.md](V2.md) for interfaces, accounting semantics and exact reproduction.
Historical version-1 artifacts are preserved and do not certify version 2.
Windows/WSL setup is documented in `WINDOWS_DEVELOPMENT.md`; WSL is development
infrastructure, never a replacement for either native qualification host.
