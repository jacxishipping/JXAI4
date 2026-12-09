# AArch64 execution under qemu-user: **Executed, not ARM-validated**

Status: **Executed under emulation.** Recorded 2026-12-08.
This does **not** change the release gate. `3.0.0` remains untagged and unpublished.

`docs/API_BASELINE_PROVENANCE.md:127` previously classified aarch64 as
"Verified by cross-generation, **not** ARM runtime validated", on the grounds that
nothing on the aarch64 side had ever run. The second half of that reasoning can
now be improved without overstating it: aarch64 **code** did execute. No aarch64
**hardware** did. Those are different claims and this document keeps them
apart.

## What was run

```
cargo test --workspace --target aarch64-unknown-linux-gnu --locked
```

per the procedure in `docs/SIMD_KERNELS.md:174-188`, on this host
(8 vCPU AMD EPYC, x86_64, no GPU):

```
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"
QEMU_LD_PREFIX=/usr/aarch64-linux-gnu
```

## Results

| Target | Executed | Passed | Failed | Ignored | Doc-tests |
|---|---|---|---|---|---|
| `aarch64-unknown-linux-gnu` | 461 | **461** | **0** | 9 | 0 (not cross-run) |
| `x86_64-unknown-linux-gnu` (baseline) | 461 | **461** | **0** | 9 | 15 |

**Exact parity on executable tests: 461 vs 461, 0 failures on both.**

The 15-test difference between the two *totals* is doc-tests: cargo does not run
them for a cross target. It is not a coverage gap in the aarch64 suite, and an
earlier draft of this comparison mistakenly reported 476-vs-461 as a discrepancy
for exactly that reason. Comparing like with like gives parity.

The 9 ignored on each are the same checkpoint-gated tests, which need pinned model
assets and are ignored on both targets:
`bf16_checkpoint`, `gemma3_checkpoint`, `llama_checkpoint`, `mistral_checkpoint`,
`quantized_checkpoint`, `qwen2_checkpoint`, `registry_checkpoints`,
`spm_checkpoint`, `rci_runtime`.

## Why this is not a self-fulfilling run

Three independent checks, because a test suite that silently ran the wrong binary
would prove nothing:

1. The binaries are genuine ARM ELF and not x86:
   `ELF 64-bit LSB pie executable, ARM aarch64`.
2. They refuse to execute natively:
   `qemu-aarch64: Could not open '/lib/ld-linux-aarch64.so.1'`.
   Execution is therefore real emulation, not the host running its own build.
3. NEON is genuinely advertised to the emulated process:
   `AT_HWCAP = 0x12ffffffb`, `ASIMD (NEON) = YES`, `FP = YES`.

Point 3 matters for the SIMD kernels: `rci-kernels` dispatches on reported
capability, so the NEON path is reachable and the tests that assert
`report.selected.backend` against live feature detection
(`crates/rci-kernels/tests/simd.rs:159-188`) are exercising a real selection, not
a hard-coded one.

## What this does and does not establish

**Does establish:**
- The aarch64 build compiles and links against aarch64 targets.
- 461/461 executable tests produce the same pass/fail outcome on aarch64 as on
  x86_64.
- NEON-gated dispatch resolves as available and selects SIMD backends under
  emulation.

**Does not establish:**
- **ARM hardware validation.** qemu-user emulates instructions; it does not
  reproduce a Cortex/Neoverse core's cache behaviour, memory ordering under real
  parallelism, or frequency/thermal effects.
- **Performance of any kind.** Emulation timings are meaningless as performance
  data. `rci-bench` numbers from this run must never be reported. Timing-sensitive
  assertions that happen to pass under emulation are not evidence a real ARM
  machine would pass them.
- Anything about numerical behaviour that depends on real hardware FP behaviour
  differing from qemu's implementation.
- Codestral or Mistral real-corpus parity. Those are separate, unchanged gaps.

## Classification

| Before | After |
|---|---|
| aarch64 cross-generation — **not** ARM runtime validated | aarch64 **executed under qemu-user emulation**, 461/461 parity — **still not ARM-hardware validated** |

This is a genuine improvement in evidence: "nothing ARM ever ran" is no longer
accurate. It is deliberately *not* a promotion to Validated. The release gate
stays closed.

Closing the remaining gap needs real aarch64 hardware and would require re-running
this suite there — including the 9 checkpoint-gated tests, which are ignored here
for asset reasons, not architecture reasons.

## Reproducing

```bash
cd JXAI4
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_LINKER=aarch64-linux-gnu-gcc
export CARGO_TARGET_AARCH64_UNKNOWN_LINUX_GNU_RUNNER="qemu-aarch64 -L /usr/aarch64-linux-gnu"
export QEMU_LD_PREFIX=/usr/aarch64-linux-gnu
cargo test --workspace --target aarch64-unknown-linux-gnu --locked
```

Prerequisites are already installed on this host (`qemu-user` 1:11.0.3,
`aarch64-linux-gnu-gcc`, rust target `aarch64-unknown-linux-gnu`).
No network access is required for the test run itself; the cross-build uses the
existing vendored lockfile and `--locked` refuses to change it.
