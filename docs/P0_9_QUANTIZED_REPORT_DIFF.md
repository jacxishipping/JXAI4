# P0-9: `QuantizedReport` snapshot difference

Status: **analysis complete, regeneration pending a compatible host.**
Owner decision 2026-12-08 required five steps for this type specifically, because
it is not a pure addition:

1. Identify the exact public API difference.
2. Determine whether it is intentional.
3. Document the compatibility consequence.
4. Regenerate the snapshots.
5. Review the resulting diff independently.

Steps 1-3 are done below. Steps 4-5 need a host where
`cargo-public-api 0.44.2` builds; that is P0-9's approved route and is not worked
around here. **The verification process is not weakened to accommodate the local
`curl-sys`/OpenSSL 4.0.3 incompatibility.**

This document deliberately does **not** describe the change as "pure addition".

## 1. The exact difference

`docs/api/x86_64-unknown-linux-gnu/rci-runtime.txt` claims, for
`rci_runtime::decoder::QuantizedReport`:

| Snapshot claim | Line |
|---|---|
| five public fields: `columns`, `format`, `operation`, `rows`, `tokens` | `:419-423` |
| `impl core::marker::Copy` | `:431` |
| `impl core::cmp::Eq` at `:426`, `PartialEq` at `:427` | `:426-428` |

The source at `crates/rci-runtime/src/decoder.rs:522-534` is:

```rust
#[derive(Debug, Clone)]
pub struct QuantizedReport {
    pub operation: QuantizedOperation,
    pub format: QuantFormat,
    pub tokens: usize,
    pub rows: usize,
    pub columns: usize,
    pub kernels: Vec<quantized::SelectionReport>,
    pub requested_threads: usize,
    pub effective_threads: usize,
    pub workspace_bytes: usize,
}
```

So the snapshot is wrong in two independent ways:

1. **Four missing fields**: `kernels`, `requested_threads`, `effective_threads`,
   `workspace_bytes` are absent from the snapshot.
2. **Three impossible impls**: `Copy`, `Eq` and `PartialEq` cannot hold while a
   `Vec<quantized::SelectionReport>` field exists. `Vec<T>` is not `Copy`, so a
   struct containing one can never be `Copy`; and `Eq` needs every field to be
   `Eq`, but `kernels::quantized::SelectionReport` at
   `crates/rci-kernels/src/quantized.rs:38-39` derives only
   `Debug, Clone, Serialize` — no `Eq`.

Point 2 is the stronger finding. A stale snapshot is an out-of-date record. This
snapshot claims trait implementations that **could not have compiled**, which means
it was never a valid capture of any revision of this file.

## 2. Is it intentional?

No. It cannot be: `Copy` plus `Vec` is rejected by the compiler, so no version of
the source could have produced those lines. This is a **defect in the snapshot
artifact**, not a deliberate API decision.

The history confirms the struct never had five fields, so the snapshot does not
describe any revision that exists in this repository:

| Revision | `QuantizedReport` fields | `Copy` derive |
|---|---|---|
| `89ecc3a` (snapshot origin) | 9 (incl. `Vec` field) | absent |
| `0833532` | 9 | absent |
| `98aeb21` | 9 | absent |
| `1afc412` (current) | 9 | absent |

`docs/api/x86_64-unknown-linux-gnu/rci-runtime.txt` is attributed to `89ecc3a` by
`git log`, yet at `89ecc3a` the struct already held the `Vec` field. The snapshot
therefore records a **superset of impls that the struct at its own origin commit
did not have**, and a **subset of that struct's fields**. Both directions are
wrong, which rules out a simple "taken before the field was added" explanation.

**Conclusion:** the baseline capture is corrupted or was hand-edited, not merely
stale. This is why P0-9 needs a real regeneration rather than a textual patch. A
hand-written correction would repeat exactly the failure being corrected.

## 3. Compatibility consequence

Because the claim was never achievable, nothing that currently compiles can depend
on the false impls — you cannot call `Copy` on a type that is not `Copy`. So the
practical consequence is about **reported** compatibility, not broken callers:

- **Consumers reading the baseline** were told `QuantizedReport` was `Copy`/`Eq`
  and had five fields. Anyone who wrote code against the *document* rather than
  the crate would fail to compile. Regeneration corrects the document.
- **The v1 baseline gate**: `docs/api/README.md` states CI compares new output
  against these files and that they must not be replaced merely to make CI green.
  Regeneration must therefore be reviewed as a diff, not accepted wholesale.
- **Semver**: the v2 struct is *narrower* in traits (`Copy`, `Eq`, `PartialEq`
  removed) and *wider* in fields. Removing a trait impl is breaking for anyone who
  relied on it; adding public fields is breaking for exhaustive struct literals
  and non-`..` patterns. Both are already true of the shipped crate, so the true
  compatibility statement is that **the baseline was wrong**, not that 3.0.0 newly
  broke it.

## What steps 4-5 must do

1. Regenerate on a host where `cargo-public-api 0.44.2` builds.
2. Diff `rci-runtime.txt` first: expect the four added fields and the three
   removed impls for `QuantizedReport`, and no other change in that file.
3. If any *other* file changes, stop and account for it before accepting: that
   would mean more than the known defect.
4. Record the regeneration host, tool version and command, so the new baseline has
   provenance. The old one had none that survives checking.

## Blocker, stated precisely

`cargo-public-api`'s dependency chain includes `curl-sys`, which builds against the
system OpenSSL. This host has OpenSSL 4.0.3 (`openssl-sys 0.9.88` reports it via
`pkg-config`), which the CLI cannot build against. The fix is a compatible host,
not a patched verifier and not a hand-edited snapshot.
