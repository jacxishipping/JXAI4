# Contiguous FP32 AVX2 and NEON kernels

`KernelRegistry::new()` registers eighteen scalar references plus eight contiguous
native architecture SIMD candidates on x86-64 or AArch64. The optimized operations are
Add, Multiply, Scale, Dot, GEMM, GEMV and AddRows. IDs are `avx2.f32.OP` or
`neon.f32.OP`; successful dispatch reports establish which implementation ran.
`KernelRegistry::scalar()` explicitly registers only references for numerical
oracles and scalar baseline measurements. Other architectures retain scalar
execution. Existing scalar source functions remain public and unchanged.

All SIMD operands must be contiguous, with ordinary FP32 alignment. Unaligned
vector loads/stores accept offsets that do not meet vector-width alignment.
Vector tails are handled explicitly, including every length from zero upward.
Matrices retain `[M,K] * [K,N]` and `[M,K] * [K]` conventions. GEMM vectorizes
across N, preserving increasing K accumulation order and separate multiply/add;
GEMV and Dot use independent FP32 lane accumulators followed by a lane sum.
GEMV and Dot reduction order differs from the scalar reference, so cancellation and
overflow results need not match bit-for-bit. Finite differential tests use an
absolute forward-error allowance proportional to K and sum of absolute products.
Elementwise operations and GEMM match scalar results exactly in the exercised
finite cases. IEEE NaN/infinity/signed-zero operations are not approximated.

## Compressed Q8_0 and Q4_0 GEMV

`rci_kernels::simd::q8_row_dot` and `q4_row_dot` each dot one compressed row
with FP32 activations. `quantized::run` selects them as `avx2.q8_0.gemv` /
`neon.q8_0.gemv` and `avx2.q4_0.gemv` / `neon.q4_0.gemv` for fewer than
`OUTPUT_TILE` (16) tokens on Q8_0 or Q4_0 weights.

Before these paths existed, small token counts took `Fallback::SmallWorkload` and
ran the scalar reference: `weights.gemv` per token, which decodes every block
through `decode_block` into a scratch array even though the activations reuse the
same weights. That is the shape of every autoregressive step, so the slowest path
was the one decode always took.

The guard is the tile width, not a tuned constant. The blocked GEMM packs a full
`OUTPUT_TILE` of rows regardless of how many are live, so at `tokens=1` it packs
16x the rows it needs. Measured on the Qwen2.5-0.5B projection shapes the GEMV
stays ahead through 12 tokens and the two cross at 16, which is exactly
`OUTPUT_TILE` — the point at which no rows are wasted. An earlier `tokens < 4`
guard was far too conservative: the GEMV was still ~2x faster than the blocked
GEMM at 12 tokens on every shape measured.

Vectorizing the GEMV is worth more than relaxing the blocked-GEMM guard, which
remains a regression on the wide projections.

Arithmetic: 32 `i8` values are widened exactly to FP32 and multiplied by the
block's FP16 scale *before* multiplying by the activation, matching the scalar
expression `(q*d)*a` element for element. Only the summation order differs —
lane-wise FP32 accumulators rather than one increasing-index sum — so results
agree with the scalar reference within the documented reduction bound but are not
bit-identical. Scale widening reuses `rci_quant::half_to_f32`, which is the same
exact IEEE binary16 decoder the scalar path uses, so there is one scale decoder.

No heap allocation, no retained packing and no threads. `q8_row_dot` revalidates
whole 34-byte block alignment, payload length and feature usability before using
intrinsics, so calling it directly cannot bypass the ISA check.

Unlike the FP32 kernels, the compressed paths are not registry entries: the
quantized dispatcher has always chosen its own implementation and reported a
kernel id in `SelectionReport`. `avx2.q8_0.gemv` / `neon.q8_0.gemv` therefore do
not appear in `KernelRegistry::descriptors()`, and kernel-registry counts do not
include them. The Q4_0 GEMV is the same case: `avx2.q4_0.gemv` / `neon.q4_0.gemv` are
reported ids, not registry descriptors. Each id comes from `simd::q8_row_dot_id()`
or `q4_row_dot_id()`, next to the dispatch that selects the backend, so the
reported id cannot name a backend that was not compiled in.

Workspace accounting differs by path and the report says so explicitly: the
blocked GEMM reports its packing workspace and stack payload, while the GEMV
acquires nothing and reports zeros for both. A zero here means "no workspace
required", not "not measured".

Measured on 4 physical AMD EPYC-Turin cores, `--release`, Qwen2.5-0.5B Q8_0
shapes. Per-operation figures came from a temporary profiling harness used during
development and not committed, so they are indicative rather than reproducible;
the end-to-end decode figures below are reproducible with `v2-prefill`. Neither
is a qualified benchmark — `scripts/qualify_v2_performance.py` refuses this host
(it requires at least 8 physical cores and 64 GiB), and see `docs/V2_STATUS.md`
for what qualification still requires:

| projection | tokens | scalar | SIMD | kernel |
|---|---|---|---|---|
| q/k/v/o 896x896 | 1 | 0.63 ms | 0.05 ms | `avx2.q8_0.gemv` |
| gate/up 4864x896 | 1 | 3.39 ms | 0.26 ms | `avx2.q8_0.gemv` |
| down 896x4864 | 1 | 3.41 ms | 0.24 ms | `avx2.q8_0.gemv` |
| lm_head 151936x896 | 1 | 106.4 ms | 11.4 ms | `avx2.q8_0.gemv` |
| lm_head 151936x896 | 3 | 321.7 ms | 34.0 ms | `avx2.q8_0.gemv` |

Q4_0 had no vectorized GEMV at all, so Q4_0 decode was scalar at every token
count. With `avx2.q4_0.gemv` in place, measured per token on the same shapes and
host (scalar 3.071 ms for gate/up, 96.282 ms for `lm_head`):

| projection | tokens | scalar | SIMD | kernel |
|---|---|---|---|---|
| q/k/v/o 896x896 | 1 | 0.571 ms | 0.074 ms | `avx2.q4_0.gemv` |
| gate/up 4864x896 | 1 | 3.071 ms | 0.410 ms | `avx2.q4_0.gemv` |
| down 896x4864 | 1 | 3.103 ms | 0.401 ms | `avx2.q4_0.gemv` |
| lm_head 151936x896 | 1 | 96.282 ms | 12.913 ms | `avx2.q4_0.gemv` |

Q4_0 and Q8_0 land close together because the GEMV is bound by reading the same
number of activation bytes per output row; Q4_0's halved payload does not halve
the loop. The Q4_0 win is against *its own* scalar baseline, not against Q8_0.

Decode is a single-token step, so it already took the GEMV below the old 1-3
token guard and the guard widening does not change single-token latency. What the
wider guard buys is batched serving: a 4-to-15 token batch on Q8_0 now stays on
the GEMV instead of crossing into the blocked GEMM, which is measured 3-4x slower
per token over that range. Q4_0 at one token is the other case that moved, since
it had no GEMV at all before this change.

End to end via `v2-prefill --features v2`, one requested thread, AMD EPYC-Turin
(4 physical / 8 logical cores), release profile, Qwen2.5-0.5B Q8_0
(`ca59ca7f13d0e15a8cfa77bd17e65d24f6844b554a7b6c12e07a5f89ff76844e`), greedy
decode over 16 steps after reset, median of 3 runs: 57.7 ms/step at 512 cached
tokens (17.34 tok/s) and 89.3 ms/step at 2048 (11.20 tok/s), against
400 ms/step (2.5 tok/s) and 435 ms/step (2.3 tok/s) before this change.
`selected_kernel_ids` confirms `avx2.q8_0.gemv` ran in both cases. Report:
`target/benchmark-reports/v2-decode-gemv.json`, which records the build, host,
CPU identity and prompt hashes.

Prefill is unchanged by this change (8502 ms vs 8733 ms at 512 tokens, 66116 ms
vs 67481 ms at 2048, inside run-to-run variance), so prefill remains the larger
gap to the reference implementation and the subject of separate work.

Pointwise FP32 operators and causal attention were also measured and are *not*
decode bottlenecks at these shapes: rms_norm/swiglu/rope total ~0.035 ms per
layer at one token and attention is 0.65 ms at 512 keys, against ~9-10 ms for the
quantized projections alone. They remain scalar and are future work only if a
profile shows otherwise.

Runtime selection checks detected process-usable AVX2 or NEON, architecture and
contiguous layouts. Missing, unknown or OS-disabled feature evidence rejects
SIMD candidates. Scalar fallback handles strided, padded, transposed and broadcast
views. Safe `rci_kernels::simd::run` also validates shapes/layouts and rechecks CPU
usability independently, so bypassing registry selection cannot bypass ISA
checks. Unsupported requests and invalid layouts fail before output writes.
No global target-cpu flags are required; optional instructions stay in private
`target_feature` functions. No FMA extension is required or used explicitly.

The private intrinsics modules are the only kernel modules allowing unsafe code.
Each unsafe block records feature, bounds, alignment, aliasing, pointer lifetime
and threading assumptions. Slices originate in checked tensor views; mutable
outputs cannot alias inputs in safe callers. Chunk guards prove every vector
load/store stays in an allocation. No pointers escape, no shared mutable state
is introduced, and functions allocate no heap payload. Packed GEMM uses bounded stack arrays. The outer safe entry point
checks all semantic preconditions. This is an author review, not an independent
unsafe audit. Miri/sanitizer execution and native non-AVX x86 hardware checks have
not run; test-only capability removal verifies the built-in fallback path.

Six differential/dispatch tests cover all vector lengths 0..65 plus larger
tails, eight input/output offsets, guard preservation, matrix dimensions with
zero/odd axes and every vector tail, IEEE special values, direct API rejection
and automatic/forced-scalar selection. A registry unit test removes usability
from actual compiled candidates and proves scalar fallback without execution.
Full transformer and incremental/reference tests exercise the automatic path.
The optional stories260K greedy regression passes on this AVX2 host. AArch64
all-target cross-compilation passes. Native NEON correctness tests pass in ARM64 CI
(including run `47269170371` for commit `f4c70d5`).

Differential tests compare values, so they cannot show that a load stayed inside
its payload: a surplus byte that is loaded and discarded never changes the
result. `tests/simd_bounds.rs` covers that property. It maps the payload so its
last byte ends a page whose successor is `PROT_NONE`, making any over-read a
fault. The Q8_0 NEON kernel previously strided four lanes while `vld1_s8` loads
eight, reading four bytes past the final block; that version faults under this
test while every differential test passed. The test also guards the activation
slice, since the same stride error could over-read there instead.

## Reproducible local measurements

### AArch64 execution on an x86-64 host

The NEON kernels can be executed, not merely cross-compiled, on an x86-64 host
using user-mode emulation. This confirms dispatch and numerics on the same
machine that runs the x86-64 suite:

```sh
apt-get install -y qemu-user gcc-aarch64-linux-gnu libc6-dev-arm64-cross

export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"
# Tests that spawn their own binaries need the prefix in the environment.
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu

cargo test --workspace --target aarch64-unknown-linux-gnu --locked
```

`QEMU_LD_PREFIX` is required because cargo's runner flag does not propagate to
child processes started inside a test; without it those children fail to find
`ld-linux-aarch64.so.1` and the failure looks like a test bug.

Emulation proves the NEON path is selected (`available = true` plus a
`neon.*` kernel id in `SelectionReport`) and that its arithmetic matches the
scalar reference. It does **not** prove memory bounds: qemu-user does not fault
on a heap over-read any more than native execution does. A kernel that loads
past the end of its payload passes every differential test on both. Bounds are
covered separately by `crates/rci-kernels/tests/simd_bounds.rs`, which places
the payload flush against a `PROT_NONE` guard page so an over-read faults.

```sh
cargo run --release -p rci-bench --example compare-backends --locked \
  > /tmp/simd-comparison.json
```

The example uses identical deterministic inputs, independent FP64 verification,
100 measured executions after 10 warmups, and the same checked registry/reporting
scope for scalar and automatic backends. The original Criterion scalar benchmark
continues to force scalar execution. Raw samples, selected kernels, source/build
metadata, host capabilities and environment are in
[simd-x86_64.json](qualification/simd-x86_64.json). Scalar runs precede automatic
runs; this is a local exploratory comparison without randomized ordering, CPU
pinning or controlled frequency/background load. It compares the project's
checked scalar baseline, not tuned BLAS or llama.cpp. No whole-model or NEON
speed claim follows from these microbenchmarks.

On the recorded AMD EPYC Linux x86-64 host, medians in nanoseconds were:

| Operation | M,K,N | Scalar | AVX2 | Ratio |
|---|---|---:|---:|---:|
| GEMM | 8,16,8 | 3,649 | 280 | 13.0× |
| GEMM | 32,64,32 | 166,540 | 5,130 | 32.5× |
| GEMM | 64,128,64 | 1,343,380 | 50,771 | 26.5× |
| GEMM | 31,65,33 | 173,500 | 8,270 | 21.0× |
| GEMV | 32,64,1 | 4,920 | 400 | 12.3× |
| GEMV | 128,256,1 | 73,890 | 2,520 | 29.3× |
| GEMV | 512,512,1 | 589,630 | 24,040 | 24.5× |
| GEMV | 31,65,1 | 4,860 | 410 | 11.9× |

The eighth candidate is packed GEMM with shape-aware selection; see
[PACKED_GEMM.md](PACKED_GEMM.md) for arithmetic, stack bounds and measurements.

Native packed-GEMM measurements now cover AVX2 and NEON in CI run
`47301080029`; raw reports and attribution limits are in PACKED_GEMM.md.
M3 acceptance remains open pending broader performance evidence and review. SIMD RMSNorm,
RoPE and nonlinear operator paths, optional AVX-512/SVE,
shape tuning and whole-model performance work are separate remaining slices.
