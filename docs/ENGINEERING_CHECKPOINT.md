# Engineering checkpoint: pre-validation release state

Recorded 2026-12-08. This is a **documented checkpoint, not a release**. Version
`3.0.0` is untagged and unpublished; the release gate is closed.

Its only purpose: when the two outstanding validations are eventually performed
(P0-5B real-corpus parity, Codestral logits), their results must be comparable
against one fixed state. This file pins that state.

Not a git tag **by design.** The owner has kept `3.0.0` untagged until publication
is explicitly authorized, so the checkpoint is recorded as data and verified by
`scripts/checkpoint_gate.sh` rather than by a tag.

## The state

| Property | Value |
|---|---|
| Checkpoint commit | `55281bd50e5ae9b50b19fbcf1459241f101c09f0` (`55281bd`) |
| Tree | `4bc0ad631cf60895c791b8f3b447ea606244103b` |
| Rust source fingerprint | `4f7a6a96ed1d0ebdee02571d9852a8443713fa21b29d3cb8b8796665c5e4146d` |
| Version | `3.0.0` |
| Tags | **0** |
| v3 snapshot aggregate sha256 | `6a30823fdbf1b92aa7937e8c97d470f92e399c1cbeb15f06c785e7e0bcd924d6` |
| v3 `report.json` sha256 | `3c6df65bc3450abc8fa5c98c537caa094095d7c99b9d66e57881e2165ff83575` |
| Test suites | 102 suites, 476 tests, 0 failures |

## What this checkpoint asserts

- Working tree clean; no uncommitted or untracked work.
- Validation-relevant paths identical to the checkpoint commit. Note that `HEAD`
  legitimately advances past `55281bd` as documentation and scripts are added —
  this file itself is such a commit. The checkpoint pins *content*, not position.
- Rust sources, manifests (`Cargo.toml`, `Cargo.lock`, `rust-toolchain.toml`), and
  all three API baselines (`docs/api`, `docs/api-v2`, `docs/api-v3`) unchanged
  relative to the checkpoint commit.
- All 26 v3 snapshot files present and byte-matching the recorded aggregate.
- Historical baselines `docs/api` and `docs/api-v2` untouched, 26 files each.
- Zero tags.

## What this checkpoint explicitly does NOT assert

It is not validation evidence, and passing it must never be read as "the release
is ready".

| Item | Classification | Why |
|---|---|---|
| P0-5A HF sidecar mechanism | Implemented, **not** Validated | Synthetic fixtures only; no real Mistral corpus |
| P0-9 snapshot regeneration | Implemented / Verified-by-regeneration, **not** Validated | Generated documentation is an observation, not runtime evidence |
| x86_64 regeneration | Verified by regeneration | Real renderer output, reproduced |
| aarch64 cross-generation | Verified by cross-generation, **not** ARM runtime validated | Cross-compiled; no ARM hardware executed anything |
| **P0-5B real corpus parity** | **Deferred** | No genuine `tokenizer.json` / GGUF on this host |
| **Codestral logits** | **Deferred** | No pinned checkpoint; no suitable host |

`scripts/checkpoint_gate.sh` enforces that both P0-5B and Codestral remain labelled
`Deferred`. If someone greps for a promotion, the gate fails.

## How to verify

```bash
./scripts/checkpoint_gate.sh
# CHECKPOINT GATE: PASS (2 evidence gaps PENDING, not validated)
```

Expected output ends with exactly that line: PASS for the state, and the two gaps
still PENDING. A PENDING line is **not** a pass and must never be quoted as one.

The gate fails if any validation-relevant path drifts from `55281bd`, if the v3
bytes change, if a tag appears, or if either evidence gap stops being labelled
`Deferred`. Negative-tested: source drift and a dirty tree both return exit 1.

## When a new checkpoint is warranted

Record a new one deliberately — do not edit these hashes in place — when:

- a Rust source, manifest, or baseline change lands (required), or
- either outstanding validation is actually performed and its evidence committed.

Any genuine validation result should be committed alongside a new checkpoint that
includes the real asset identity (tokenizer hash, checkpoint hash, host), so the
claim is reproducible rather than asserted.
