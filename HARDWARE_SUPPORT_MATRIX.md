# Hardware support matrix

Read-only evidence audit, 2026-12-08. Audit section 6. Every claim is cited to
`path/to/file:LINE` or marked **UNVERIFIED**.

The governing fact is `DECISIONS_AND_RISKS.md:16`:

> **ADR-010 | GPU out of scope | CPU-only project | Separate project scope approval**

and `docs/V3.md` "Non-goals": "GPU or accelerator execution."

## 1. The rule used in this document

A backend is only reported as supported if the repository contains **(a) code,
(b) tests, and (c) measured results**. The table states each separately, because
code without tests is not support, and tests without measurements are not a
performance claim.

## 2. Backend-by-backend

### 2.1 NVIDIA CUDA

| Criterion | Evidence |
|---|---|
| Code | **None.** No `cuda` source, crate, dependency or `target_feature` exists. `grep -rni "cuda\|rocm\|metal\|vulkan\|wgpu\|opencl\|hip" crates/*.rs crates/*.toml Cargo.toml` returns no kernel or backend hits (only `ownership` word matches). `Cargo.lock` has no GPU dependency. |
| Tests | **None.** |
| Measured results | **None.** |
| Build complexity | Not applicable: there is nothing to build. |
| CI requirements | Not applicable. |
| Maintenance cost | Zero today, by design (`DECISIONS_AND_RISKS.md:16`). |
| Quantization support | Not applicable. |

### 2.2 AMD ROCm

| Criterion | Evidence |
|---|---|
| Code | **None.** Same grep as above: no HIP or ROCm references. |
| Tests | **None.** |
| Measured results | **None.** |

### 2.3 Apple Silicon (Metal / Accelerate)

| Criterion | Evidence |
|---|---|
| Code | **None.** No Metal, no `aarch64-apple-darwin` target handling. `docs/WINDOWS_DEVELOPMENT.md` exists for Windows/WSL, but no Apple document or CI job exists. |
| Tests | **None.** |
| Measured results | **None.** |
| Note | The AArch64 path is generic NEON (`crates/rci-kernels/src/simd/aarch64.rs`), which would compile on Apple Silicon, but that is compilation, not support. `docs/HARDWARE_DISCOVERY.md` states non-Linux topology and memory are "currently unknown", so Apple Silicon discovery is unimplemented. |

### 2.4 Intel GPU

| Criterion | Evidence |
|---|---|
| Code | **None.** No Level Zero, SYCL or oneAPI references. |
| Tests | **None.** |
| Measured results | **None.** |

### 2.5 CPU (the only supported backend)

| Criterion | Evidence |
|---|---|
| Code | **Yes.** x86-64: `crates/rci-kernels/src/simd/x86_64.rs` (271 lines, AVX2); AArch64: `crates/rci-kernels/src/simd/aarch64.rs` (273 lines, NEON). Scalar reference: `crates/rci-kernels/src/scalar.rs`. |
| Tests | **Yes.** `crates/rci-kernels/tests/` has 10 test files including `simd.rs`, `simd_bounds.rs`, `packed_gemm.rs`, `quantized.rs`, `dispatch.rs`. Guard-page bounds test: `crates/rci-kernels/tests/simd_bounds.rs`. |
| Measured results | **Partially yes, on limited hosts.** AVX2 microbenchmarks in `docs/SIMD_KERNELS.md` (AMD EPYC Linux x86-64 table); NEON correctness in ARM64 CI. The baseline no-AVX KVM run passed 360 tests (`docs/BASELINE_X86.md`, run `47428508232`). The v2 performance gate is **not** met: `docs/V2_STATUS.md` lists the 2x prefill matrix as pending. |
| Architectures | x86_64, aarch64. `docs/HARDWARE_DISCOVERY.md`: "x86_64, aarch64, or unknown". Other architectures fall back to scalar (`docs/SIMD_KERNELS.md`: "Other architectures retain scalar execution"). |
| Quantization support | Q4_0, Q8_0 (block), F16, BF16 (scalar-float), K-quant decode functions (`rci-quant/src/kquant.rs`, not wired into loader per `docs/API_REVIEW.md` K-quant entry). FP32 activations only. |
| Build complexity | Low: pure Rust, no C/C++ toolchain, no GPU SDK. |
| CI requirements | Native Linux x86-64 and AArch64 runners (`.github/workflows/ci.yml:14`: `runner: [ubuntu-24.04, ubuntu-24.04-arm]`), plus a KVM-capable host for the baseline gate (`.github/workflows/baseline-x86.yml:32`: `runs-on: ubuntu-24.04`). |
| Maintenance cost | Moderate: the AVX2/NEON intrinsic modules are the only `unsafe` code (`docs/SIMD_KERNELS.md`: "The private intrinsics modules are the only kernel modules allowing unsafe code"). |

### 2.6 Vulkan

| Criterion | Evidence |
|---|---|
| Code | **None.** No `vulkan` or `ash` reference. |
| Tests | **None.** |
| Measured results | **None.** |

## 3. What the repo ACTUALLY has today: SIMD paths

| Path | Exists? | Where |
|---|---|---|
| **AVX2** | **Yes** | `crates/rci-kernels/src/simd/x86_64.rs:7` onwards, every function `#[target_feature(enable = "avx2")]` (7 occurrences). Runtime guard `crates/rci-kernels/src/simd/mod.rs:43` (`is_x86_feature_detected!("avx2")`). |
| **NEON** | **Yes** | `crates/rci-kernels/src/simd/aarch64.rs:7` onwards, `#[target_feature(enable = "neon")]` (7 occurrences). Runtime guard `crates/rci-kernels/src/simd/mod.rs:47`. |
| **AVX-512** | **No kernel.** | `crates/rci-hardware/src/features.rs:31` *detects* `avx512f` for the hardware report only. There is no AVX-512 `target_feature` and no AVX-512 kernel. `docs/V3.md:248` lists AVX-512 kernels as a **W6 deliverable**, and `docs/SUPPORT_MATRIX.md` says "Optional AVX-512/SVE are not promised." |
| **SVE / SVE2** | **No kernel.** | `crates/rci-hardware/src/features.rs:51` detects `sve`/`sve2` for the report. No SVE `target_feature`, no SVE kernel. `docs/V3.md:248` lists SVE kernels as a W6 deliverable. |

So the answer to "do AVX-512 or SVE exist at all" is: **detection exists,
kernels do not.** The hardware crate reports them; the kernel crate does not
implement them. `docs/HARDWARE_DISCOVERY.md` also notes "SVE vector length is not
queried yet", so even detection is incomplete for SVE.

### 3.1 Operations actually vectorized

From `crates/rci-kernels/src/simd/x86_64.rs` and the registry mapping at
`crates/rci-kernels/src/registry.rs:643-649`: Add, Multiply, Scale, Dot, GEMM,
GEMV, AddRows, plus packed GEMM (`gemm_packed_tile`, `x86_64.rs:112`) and
compressed `q8_row_dot` (`x86_64.rs:184`) / `q4_row_dot` (`x86_64.rs:229`).

### 3.2 What is scalar only

`docs/SIMD_KERNELS.md` last line: "SIMD RMSNorm, RoPE and nonlinear operator
paths, optional AVX-512/SVE, shape tuning and whole-model performance work are
separate remaining slices." `docs/KERNEL_REGISTRY.md` confirms the registry has
18 scalar descriptors and 8 native SIMD candidates on x86-64/AArch64.

### 3.7 No FMA is used

`grep -rn "fma\|mul_add" crates/rci-kernels/src/` returns nothing. `docs/SIMD_KERNELS.md`
states "No FMA extension is required or used explicitly." This is a deliberate
numerical-stability choice, not a hardware gap.

## 4. Qualification hosts: what is missing

| Host | Exists? | Evidence |
|---|---|---|
| Controlled 8-core / 64 GiB `rci-v2-qualified` runner | **No.** | `docs/V3.md` preconditions: "The controlled qualification runner (`rci-v2-qualified`, 8 physical cores, 64 GiB) does not exist in this environment." `docs/V2_STATUS.md` lists "Native controlled Linux hosts for both architectures" as pending. The workflow `.github/workflows/v2-performance.yml:15` targets `[self-hosted, linux, ..., rci-v2-qualified]`, which is owner-provisioned (`docs/V2.md`: "it does not allocate paid infrastructure"). |
| Bare-metal AArch64 performance host | **No.** | NEON is proven under QEMU and ARM64 CI correctness, but no AArch64 performance qualification exists. `docs/V3_STATUS.md` records cross-target equality "under emulation, not on real AArch64 hardware". |
| Multi-NUMA-node host | **No.** | `docs/SUPPORT_MATRIX.md`: NUMA is "Node-0 evidence; not verified multi-node locality". |
| AVX-512 host | **Yes, present on this audit host.** `/proc/cpuinfo` contains `avx512f` (8 of 8 CPUs), and `docs/V3_COMPLETION_REPORT.md` states "AVX-512 **is** present". No AVX-512 *kernel* exists yet, so nothing has been qualified against it. Whether every CI runner has AVX-512 is **UNVERIFIED**. |
| SVE host | **No.** This host is `x86_64` (`uname -m`), so SVE cannot execute here at all. `docs/V3_COMPLETION_REPORT.md`: "SVE is absent". |
| Multi-NUMA host | **No.** `/sys/devices/system/node/` has exactly 1 node on this host, matching `docs/V3_COMPLETION_REPORT.md`: "only 1 NUMA node". |

The practical implication: **the repo can write and locally test an AVX-512
kernel on this host, but cannot do the same for SVE, and cannot run the 2x
performance gate on either** (`docs/V2_STATUS.md`). Native AArch64 hardware
remains the missing piece for any ARM-side claim.

## 5. Recommendation: P0 / P1 / P2 / do-not-support-yet

Grounded in what the code and the missing qualification hosts can actually
support, **not** in what would be nice.

| Priority | Item | Rationale |
|---|---|---|
| **P0** | Keep CPU x86-64 AVX2 + AArch64 NEON as the only claimed backends; finish V2 performance qualification | The only backends with code, tests and some measured results. `docs/V2_STATUS.md` shows the 2x gate is the open item. |
| **P0** | Provision the controlled `rci-v2-qualified` host(s) | Every later hardware claim is blocked on this. `docs/V3.md` lists it as an owner decision. |
| **P1** | AVX-512 kernels (W6) | The detection already exists (`crates/rci-hardware/src/features.rs:31`), the dispatch design is in place, the CPU line is the supported one, and **AVX-512F is actually present on this host** (`/proc/cpuinfo`). It is P1, not P0, because AVX-512 can *downclock* and a kernel can be slower; it needs a measured win against AVX2 before it is claimed. |
| **P2** | SVE kernels (W6) | Same design reasoning for AArch64, but **no SVE host exists here** (this is an x86_64 machine) and `docs/HARDWARE_DISCOVERY.md` notes SVE vector length is not queried yet, so a kernel would also need VL handling. It can be written and cross-compiled, but not measured here. |
| **P2** | Multi-node NUMA placement verification | Hardware exists in principle, but `docs/SUPPORT_MATRIX.md` has only node-0 evidence. Useful, not urgent. |
| **P2** | Quantized SIMD for F16/BF16 | Currently `Fallback::StorageFormat` (`crates/rci-kernels/src/quantized.rs:170`); no gathered-block path exists. Requires a measured win first. |
| **Do not support yet** | NVIDIA CUDA, AMD ROCm, Apple Silicon/Metal, Intel GPU, Vulkan | Zero code, zero tests, zero measurements for each. `DECISIONS_AND_RISKS.md:16` puts GPU out of scope, and any GPU work would be a separate project-scope approval, not a V3 workstream. There is no GPU CI, no GPU dependency, and no qualification host. |

### 5.1 Why GPU is "do-not-support-yet" rather than "P2"

A GPU backend is not a matter of adding a kernel: it needs a device runtime,
memory-transfer semantics that conflict with the current `unsafe`-free
CPU tensor model, a separate CI with GPUs, and a new numerical qualification
story. `DECISIONS_AND_RISKS.md:16` makes it an owner-level scope change. Adding
"Vulkan" or "CUDA" to a support matrix today would be exactly the kind of
unverified claim the project's policy forbids (`docs/API_POLICY.md:43-44` on
unverified additions, and `docs/SUPPORT_MATRIX.md` on not claiming support from
compilation alone).

## 6. Verified vs unverified

| Statement | Status |
|---|---|
| Only AVX2 and NEON kernels exist | Verified: `crates/rci-kernels/src/simd/x86_64.rs`, `aarch64.rs` |
| AVX-512/SVE are detected but not implemented | Verified: `crates/rci-hardware/src/features.rs:31,51` vs absent `target_feature` |
| No GPU code or dependency | Verified: grep + `Cargo.lock` |
| No controlled qualification host | Verified: `docs/V2_STATUS.md`, `docs/V3.md` |
| NEON performs as well as AVX2 | **UNVERIFIED**: only QEMU and correctness CI, no AArch64 perf host |
| AVX-512 would be faster | **UNVERIFIED**: no AVX-512 kernel exists yet; the host has AVX-512F but nothing has been measured |
| SVE vector-length handling | **UNVERIFIED**: not queried (`docs/HARDWARE_DISCOVERY.md`) |
| Any GPU backend feasible | **UNVERIFIED**: out of scope, no code |
