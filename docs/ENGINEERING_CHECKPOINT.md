# Engineering checkpoint: post-parity-fix release state

Recorded 2026-12-11. This is a **documented checkpoint, not a release**. Version
`3.0.0` is untagged and unpublished; the release gate is closed.

It supersedes the 2026-12-08 checkpoint at `55281bd`, which remains in git
history and is not rewritten. Refreshed at `58cc26e`, `e5df093`, `d623950`, `91ed4cf` and `95fb022` for the
throughput harness and integer-dot additions (no public API or snapshot change), following the
rule that a Rust source change requires a new checkpoint. A new checkpoint is recorded because Rust sources
and the v3 API baseline changed: the HF tokenizer pipeline now reproduces the
pinned Mistral reference exactly (see `docs/P0_5B_TOKENIZER_PARITY.md`).

Its only purpose: when the remaining validation is eventually performed
(Codestral logits), its results must be comparable against one fixed state. This
file pins that state.

Not a git tag **by design.** The owner has kept `3.0.0` untagged until publication
is explicitly authorized, so the checkpoint is recorded as data and verified by
`scripts/checkpoint_gate.sh` rather than by a tag.

## The state

| Property | Value |
|---|---|
| Checkpoint commit | `95fb0221f955e65d18b34cecd2f030cbccb37ff6` (`95fb022`) |
| Tree | `6e2535f38f41430b2f144d60ce67b1eeb65eaaa6` |
| Rust source fingerprint | `cdcbba2665349560ffdd92a6317c1995e1487fcbba62c31651a84199d88afa77` |
| Version | `3.0.0` |
| Tags | **0** (tags pointing into this history) |
| v3 snapshot aggregate sha256 | `8effac1c12f70be64be7fb6a1c062d7621a9e34a78ccce451ef003a7b136cfe8` |
| v3 `report.json` sha256 | `b57d85f99cef1db042faafbe1d068575a646de7bdf4724b22d5b1b391ce91cf5` |
| Test suites | 103 suites, 481 tests, 0 failures |

## What this checkpoint asserts

- Validation-relevant paths identical to the checkpoint commit. Note that `HEAD`
  legitimately advances past `d1f6513` as documentation and scripts are added -
  this file itself is such a commit. The checkpoint pins *content*, not position.
- Rust sources, manifests (`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`), and
  all three API baselines (`docs/api`, `docs/api-v2`, `docs/api-v3`) unchanged
  relative to the checkpoint commit.
- All 26 v3 snapshot files present and byte-matching the recorded aggregate.
  The baseline was regenerated with the pinned renderer (`cargo-public-api
  0.44.2`, `nightly-2025-03-01`) in `d1f6513`.
- Historical baselines `docs/api` and `docs/api-v2` untouched, 26 files each.
- Zero tags in this repository's history. (A shared object store can expose
  another repository's tags; the gate counts only tags merged into `HEAD`.)

## What this checkpoint explicitly does NOT assert

It is not validation evidence, and passing it must never be read as "the release
is ready".

| Item | Classification | Why |
|---|---|---|
| P0-5A HF sidecar mechanism | Implemented, **not** Validated | Synthetic fixtures only; no real Mistral corpus |
| P0-9 snapshot regeneration | Verified-by-regeneration | Real renderer output with the pinned toolchain; still an observation, not runtime evidence |
| x86_64 regeneration | Verified by regeneration | Real renderer output, reproduced |
| aarch64 execution | Executed under qemu-user emulation, 465/465 parity; **not** ARM-hardware validated | Emulation runs instructions but not real cache/parallel timing. See `docs/AARCH64_QEMU_EXECUTION.md` |
| **P0-5B real corpus parity** | **Verified** (was Failed, previously Deferred) | Engine reproduces 84/84 pinned reference rows against the pinned pre-#158 asset; the oracle reproduces the same 84/84 first. Not Validated: the corpus is partly a documented reconstruction and the asset is not committed. See `docs/P0_5B_TOKENIZER_PARITY.md` |
| **Codestral logits** | **Deferred** | No pinned checkpoint; no suitable host |

`scripts/checkpoint_gate.sh` enforces that P0-5B remains labelled `Verified`
with its measured numbers and that Codestral remains labelled `Deferred`. A
promotion beyond that, or a removal of the evidence, fails the gate.

## How to verify

```bash
./scripts/checkpoint_gate.sh
# CHECKPOINT GATE: PASS (P0-5B VERIFIED, Codestral PENDING; release not validated)
```

The gate fails if any validation-relevant path drifts from `d1f6513`, if the v3
bytes change, if a tag appears in this history, if P0-5B stops being labelled
`Verified` or loses its measured numbers, or if Codestral stops being `Deferred`.

## When a new checkpoint is warranted

Record a new one deliberately - do not edit these hashes in place - when:

- a Rust source, manifest, or baseline change lands (required), or
- the remaining validation is actually performed and its evidence committed.

Any genuine validation result should be committed alongside a new checkpoint that
includes the real asset identity (checkpoint hash, host), so the claim is
reproducible rather than asserted.
