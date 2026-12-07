# Architecture Decisions, Assumptions and Risks

## 1. Decision register

| ID | Decision | Rationale | Revisit condition |
|---|---|---|---|
| ADR-001 | Native Rust runtime | Own execution and memory architecture | Only if a measured requirement cannot reasonably be met |
| ADR-002 | Linux first | Explicit platform target | Other OS requested |
| ADR-003 | x86-64 + AArch64 | Broad CPU coverage | New architecture target |
| ADR-004 | GGUF first | Initial model distribution format | Additional format required |
| ADR-005 | Library first | User requested SDK/library | Server product requested |
| ADR-006 | Scalar reference mandatory | Correctness oracle and portability | Never remove |
| ADR-007 | Runtime dispatch | Unknown hardware | Never assume optional ISA |
| ADR-008 | Prefill primary | Stated performance objective | Workload objective changes |
| ADR-009 | llama.cpp benchmark reference | Practical CPU inference comparator | Add further references as needed |
| ADR-010 | GPU out of scope | CPU-only project | Separate project scope approval |
| ADR-011 | Rust source API compatibility; no stable foreign ABI | Library/SDK release policy | An explicit foreign ABI requirement |
| ADR-012 | Apache-2.0 repository license, owner-approved 2026-12-04 | Owner selected the license proposed in the specification; root LICENSE and workspace metadata record it | Owner-approved licensing change; external assets keep their own licenses |
| ADR-013 | Compressed Q8_0 and Q4_0 use a dedicated SIMD GEMV below `OUTPUT_TILE` tokens; the blocked GEMM guard is not relaxed | The blocked GEMM packs a full 16-row `OUTPUT_TILE` regardless of live rows, so it wastes work below that width. Measured on Qwen2.5-0.5B shapes the GEMV wins through 12 tokens and the paths cross at 16 = `OUTPUT_TILE`, so the crossover is structural rather than tuned. The original 1–3 token guard was superseded by measurement; relaxing the blocked-GEMM guard itself is still a regression | A blocked kernel that packs only live rows |
| ADR-018 | Q4_0 gets its own SIMD GEMV; its nibble layout is not decoded to use the Q8_0 kernel | Q4_0 packs 32 values into 16 payload bytes as two nibble halves offset by 8. Widening nibbles and subtracting in FP32 is exact for 0..=15, keeps the same reduction contract, and avoids an 18→34 byte conversion pass. Q4_0 had no vectorized decode path at all | A shared dequantize-then-dot that measures faster |
| ADR-020 | SIMD bounds are proven by a guard-page test, not by qemu execution | User-mode emulation runs the NEON path and confirms dispatch and arithmetic, but neither qemu nor native execution faults on a heap over-read, so both accepted the original four-byte over-read with green tests. `tests/simd_bounds.rs` places the payload against a `PROT_NONE` page, which faults on the exact bug and passes on the fix; the reintroduced bug was used to prove the test detects it | A memory-sanitizer run that covers the same over-read class |
| ADR-021 | AArch64 execution on x86-64 uses qemu-user with `QEMU_LD_PREFIX` set | Cargo's runner flag applies only to the top-level test binary; tests that spawn their own binaries need the loader prefix in the environment or they fail to find `ld-linux-aarch64.so.1`, which reads as a code defect | Native ARM64 hardware for the acceptance run |
| ADR-019 | `Fallback::FeatureUnavailable` is reported ahead of `SmallWorkload` | A missing SIMD feature makes the vector path unreachable at every size, so reporting `SmallWorkload` for small shapes names the wrong cause and hid the regression behind a size check. Precedence now follows: policy, storage format, feature, shape, workspace | Evidence that shape should take precedence for diagnostics |
| ADR-014 | Transcendental operators keep exact scalar `exp`/`sin_cos`; SIMD may vectorize only surrounding arithmetic | AVX2/NEON have no `exp`/`sin`/`cos`; approximating them would break the module's "no approximate transcendental functions" contract and the IEEE clause. SiLU/SwiGLU/softmax/RoPE therefore gain little and are not claimed as wins | An approved, documented approximation with measured error bounds |
| ADR-015 | RoPE keeps f64 angle, sin and cos; vectorize only pair rotation and tail copy | `docs/SCALAR_KERNELS.md` fixes f64 trig rounded to f32 coefficients; f32 vector trig is not established to meet the elementwise tolerance at maximum context | Evidence that f32 trig meets the tolerance at `context_length` extremes |
| ADR-016 | Attention keeps f64 accumulation and pre-write finite validation of all keys | `Precision::F64` is a declared descriptor field and the tolerance basis; f32 accumulation is a contract change, not an optimization | A descriptor change to `Precision::F32` with a re-derived tolerance |
| ADR-017 | Quantized kernels are dispatched and reported outside `KernelRegistry` | The quantized path predates the registry and reports ids in `SelectionReport`; only the FP32 kernels are descriptors, so registry counts exclude `*.q8_0.gemv` and claims must say so | Unifying quantized dispatch under the registry |
| ADR-022 | Prefill thread scaling is limited by a serial attention term, not by the quantized GEMM | Measured 1-thread vs 4-thread prefill on Qwen2.5-0.5B Q8_0: 8637.7→5121.8 ms at 512 tokens (1.69x) but 66374.3→52751.5 ms at 2048 (1.26x), so scaling worsens as context grows. Subtracting the measured per-shape matmul estimate leaves a non-matmul term that grows 12.6x over 4x tokens (exponent ~1.8, i.e. O(tokens^2) attention) and is 70% of runtime at 2048 tokens. That term never enters `execute_rows`, so adding workers cannot shorten it. **The original attribution to `scalar.f32.causal_attention` was wrong for the block path: `new_with_blocks` routes prefill through `attend_staged_with_config` → `online::compute`, and `selected_kernel_ids` contained zero attention ids. The serial term was `online::compute`.** | A threaded or blocked attention kernel, or measured evidence that attention stops dominating |
| ADR-025 | The serial prefill attention term lives in `online::compute`, and fanning its `(token, head)` rows across workers recovers the scaling | `selected_kernel_ids` never contained an attention id, so ADR-022's `scalar.f32.causal_attention` term was unreachable on the block path. `online::compute` is the executed loop. It is row-independent (each `(t,h)` reads a KV row and writes one output row), so `online::compute_threaded` assigns disjoint row ranges to scoped workers with per-worker `value_width + min(tokens, KEY_TILE)` scratch. Measured on Qwen2.5-0.5B Q8_0, same model hash and token ids: 4-thread prefill with serial attention 5225.7 ms @512 / 54051.8 ms @2048, versus threaded attention 3506.8 ms @512 / 23423.7 ms @2048 — the attention term accounts for 1.49x at 512 and 2.31x at 2048, and 4-thread scaling at 2048 rises from 1.23x to 2.84x against one thread | Evidence that another term dominates, or that `effective_threads` collapses below the requested width |
| ADR-023 | Prefill matmul tops out near 40% of AVX2 FMA peak because the blocked GEMM is load-bound | `gemm_packed_tile` performs 8 FMA (64 FLOP) per ~20 floats loaded, ~3.2 FLOP per loaded float, where AVX2 needs ~8 to saturate the FMA ports. Measured 74 GFLOPS at 256 tokens against ~192 GFLOPS peak is this structural ceiling, not a tuning gap. Larger register tiles or a wider depth-packing would raise arithmetic intensity | A kernel measuring above ~50% of peak at the prefill shapes |
| ADR-024 | Reports must carry `effective_threads`, not only `requested_threads` | `execute_rows` derives width from `min(config.threads, max(row_width_units/16, 1))`, so a 16-token call silently runs one worker and produces the same per-unit rate as a single-token GEMV. The harness recorded only `requested_threads`, making a one-worker collapse indistinguishable from a fast single-thread kernel | Never; effective width is the only honest denominator for a scaling claim |

## 2. Assumptions

- Initial CPU model is unknown.
- Initial RAM is unknown.
- Storage may be SSD, NVMe or HDD.
- Linux is the only required OS for initial releases.
- GGUF is the initial model format.
- A library/SDK is the initial distribution.
- Models are supplied by the user or a separate approved process.
- Performance must be measured on native hardware.

## 3. Risks and mitigations

### R1 — Scope explosion across model architectures
Risk: Every model family adds metadata, tensor mapping and operator variations.

Mitigation:
- Start with one architecture.
- Maintain an explicit compatibility matrix.
- Add architecture adapters independently.
- Reject unsupported models clearly.

### R2 — SIMD complexity
Risk: Specialized kernels create unsafe code and correctness differences.

Mitigation:
- Scalar oracle.
- Narrow unsafe modules.
- Differential tests.
- Runtime feature and OS checks.
- Native hardware CI.

### R3 — Quantization mismatch
Risk: GGUF quantization layouts may be misread or unsupported.

Mitigation:
- Explicit format descriptors.
- Reference fixtures.
- Exact block-decoding tests.
- Never guess unknown type layouts.

### R4 — Misleading benchmark claims
Risk: Different token IDs, settings, builds or hardware invalidate comparisons.

Mitigation:
- Pin both engine revisions.
- Record model and input hashes.
- Normalize settings.
- Report absolute results and environment.
- Keep prefill and generation separate.

### R5 — Memory pressure
Risk: Large models, long context and KV cache exceed available RAM.

Mitigation:
- Discover available memory.
- Estimate weights/workspace/KV.
- Admission control with safety margin.
- Report actual peak RSS.
- Controlled mmap/preload modes.

### R6 — Mixed storage performance
Risk: HDD-backed mmap can incur severe page-fault latency.

Mitigation:
- Offer preload mode.
- Report page faults and load times.
- Avoid claiming mmap makes storage speed irrelevant.
- Recommend fast local storage for performance testing.

### R7 — Thread oversubscription
Risk: Nested parallelism reduces throughput and tail latency.

Mitigation:
- Central worker policy.
- Explicit threading ownership.
- Thread scaling benchmarks.
- Bounded concurrency.

### R8 — NUMA complexity
Risk: Remote memory access undermines multi-socket performance.

Mitigation:
- Add topology discovery first.
- Add optional placement after single-node baseline.
- Verify placement and remote access empirically.

### R9 — Unsupported ISA execution
Risk: Binary crashes on older CPUs or OS state is not enabled.

Mitigation:
- Baseline-compatible build.
- Isolated target-feature functions.
- Runtime usability checks.
- Forced-fallback tests.

### R10 — Dependency/MSRV drift
Risk: Dependencies or compiler versions change platform support.

Mitigation:
- Cargo.lock.
- CI on supported targets.
- Dependency audit.
- Explicit MSRV policy.

## 4. Open questions for implementation time

These do not block the architecture baseline:
- Which native x86-64 and ARM64 machines are available for CI?
- Which exact GGUF model/checkpoint is the first acceptance model?
- Which Q4/Q8 variants are required beyond Q4_0 and Q8_0?
- What minimum Linux kernel/distribution will be supported?
- Is a stable public ABI needed, or Rust API compatibility only?
- External model/test-asset redistribution remains subject to each asset's own
  license; the repository's Apache-2.0 decision does not relicense those assets.

## 5. Change control

Any change to primary objective, supported platform, model format, mandatory dependency policy or distribution model should be recorded as an architecture decision. Performance-related changes require benchmark evidence.
