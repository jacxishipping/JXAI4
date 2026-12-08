# Numerical tolerance policy

Version: 1. Decision D12 in `V3_DECISION_MATRIX.md:295-303`.

This document states, per surface, whether a comparison against the reference is
required to be bit-exact or is allowed a tolerance, and why. It exists because a
single global tolerance is the wrong default in both directions: it is too loose
for integer and bit-exact surfaces, and too strict for float reductions whose
order legitimately differs between implementations.

## The rule

1. **Bit-exact wherever the reference is deterministic.** If the reference
   produces an exact, reproducible byte or integer result, this project must match
   it exactly. No tolerance is permitted, because any difference is a defect, not
   arithmetic variation.
2. **A written justification wherever it is not.** A tolerance may be used only
   for a named surface, with the value recorded here and the reason it cannot be
   bit-exact. "Close enough" is not a justification.
3. **Never a loose global tolerance.** Option (c) from D12 is rejected: a
   tolerance wide enough to absorb every surface hides real regressions on all of
   them.

A tolerance is a property of the *comparison*, not a fudge factor for a failing
test. Raising one requires evidence that the reference itself is the looser side.

## Three tolerance classes

Every row below carries exactly one class. The class says *how much is known*, and
the classes are not interchangeable: a tolerance moves to `Measured` only when a
run against the real reference produced the number.

| Class | Meaning | May be cited as |
|---|---|---|
| **Measured** | A run against the real reference produced the observed maximum error, and the tolerance was set from it. | A validated bound. |
| **Provisional** | The value is derived from arithmetic reasoning, an analogous surface, or a narrower run. It is a holding value pending measurement. | A working bound only, never a validated one. |
| **Unvalidated** | No value is set because the reference run is blocked. | Nothing. The surface has no tolerance. |

The rule that makes this document trustworthy: **a provisional tolerance must
never be relabelled measured, and a passing synthetic test never upgrades a class.**
Synthetic fixtures prove the mechanism; they do not measure agreement with the
reference. Supplying a table for a unit test is not the same as running the real
reference on the real assets.

## Per-surface table

| Surface | Requirement | Value | Class | Justification |
|---|---|---|---|---|
| Quantized weight decoding (F16, BF16, Q4_0, Q8_0, Q4_K, Q6_K) | **Bit-exact** | — | Measured | The decode is a pure function of bytes. Any difference is a bug, and each format is proven against tables from the pinned `libggml-base.so`. |
| Token ids from any tokenizer mode | **Bit-exact** | — | Measured | An id is an integer. A near-miss is a different token, so there is no meaningful tolerance. |
| Dequantized activation values | **Bit-exact** | — | Measured | Same argument as weight decoding: pure function of bytes into the same arithmetic. |
| Full next-token probability vector (Mistral GGUF) | Tolerance | `2e-5` absolute | Measured | Float reductions over a 32,005-entry vocabulary accumulate in a different order than llama.cpp. Observed maximum error `2.887e-6` over 32,005 probabilities at five prompt lengths, recorded in `docs/MISTRAL_GGUF.md:154-158`. |
| Gemma 3 next-token probability vector | Tolerance | `2e-5` absolute | Measured | Same reason as Mistral. Measured maximum error `3.2071e-7` over five prefixes covering all 262,144 probabilities (`docs/IMPLEMENTATION_STATUS.md:1074-1080`). |
| Gemma 3 vs llama.cpp's FP16 GELU lookup | Tolerance, separately labelled | observed `1.3228e-4` | Measured | llama.cpp uses an FP16 GELU lookup table while this oracle is FP32, so the two disagree on arithmetic rather than on decoding. Labelled separately in the report instead of being folded into the oracle tolerance (`docs/IMPLEMENTATION_STATUS.md:1079-1080`). |
| HF sidecar BPE token ids (`hf_sidecar` profile) | **Bit-exact** on captured fixtures | — | Measured | The fixture ids were captured from HF `tokenizers 0.22.2`, and the engine reproduces every one. This measures the *mechanism* on explicitly identified fixtures only; **real Mistral corpus parity is not measured** (P0-5B, deferred). |
| Checkpoint logits, end-to-end (Codestral) | Tolerance | not yet set | **Unvalidated** | Requires the 13 GB checkpoint, which is not on this host (see P0-8). Deliberately left unset rather than guessed; no provisional value is shown because a guess here would be mistaken for a bound. |

## What is explicitly not covered

- **Different tokenizer outputs are never "equivalent".** A tolerance must never be
  applied to token ids to make two modes agree. If two modes disagree, the result
  is a documented difference, not a tolerated one.
- **Performance figures are not tolerances.** Timing claims come only from release
  builds on an idle host, and are outside this document's scope.
- **No variance-based thresholds.** "Within N% across runs" is not a correctness
  criterion and does not belong in a tolerance policy.

## Changing this document

Adding a tolerance requires: the surface, the value, the measured basis for the
value, and why bit-exactness is impossible. Removing one requires proving the
surface is deterministic. The end-to-end row must not be filled in without an
actual Codestral run at the pinned revision.

Changing a row's **class** is a substantive edit, not bookkeeping. Promoting any
row from Provisional to Measured requires the run, its recorded maximum error, and
a citation to the report containing it. A row is demoted to Unvalidated if the
reference it depended on turns out not to be the real one.
