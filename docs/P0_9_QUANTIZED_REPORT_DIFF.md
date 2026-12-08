# P0-9: `QuantizedReport` snapshot difference

Status: **regenerated (`docs/api-v3`).** See `docs/API_BASELINE_PROVENANCE.md` for
toolchain and revision provenance.
Owner decision 2026-12-08 required five steps for this type, because it is not a
pure addition:

1. Identify the exact public API difference.
2. Determine whether it is intentional.
3. Document the compatibility consequence.
4. Regenerate the snapshots.
5. Review the resulting diff independently.

Steps 1-3 are done below, with the route for 4-5 established. **Verification is not
weakened to accommodate the local `curl-sys`/OpenSSL 4.0.3 incompatibility.**

> **Correction notice.** An earlier version of this document (commit `504ed00`)
> claimed the v1 block "could never have compiled" and was "corrupted or
> hand-edited". **That was wrong.** The v1 block lists five scalar fields, not the
> current struct, and that five-field shape compiles cleanly with the impls it
> claims. The error came from comparing the v1 field list against the *current*
> source instead of against the type v1 actually describes. The corrected analysis
> is below; the retraction is recorded rather than quietly overwritten.

This document does **not** describe the change as "pure addition".

## 1. The exact difference

### What v1 records

`docs/api/x86_64-unknown-linux-gnu/rci-runtime.txt` records
`rci_runtime::decoder::QuantizedReport` as:

| Claim | Line |
|---|---|
| `impl core::marker::Copy` | `:431` |
| `impl core::cmp::Eq` | `:426` |
| `impl core::cmp::PartialEq` | `:427` |
| five fields: `columns`, `format`, `operation`, `rows`, `tokens` | `:419-423` |

Those five field types are all `Copy` and `Eq`: `QuantFormat` is both
(`rci-quant.txt:49`, `:44`), `QuantizedOperation` is `Copy` (`rci-runtime.txt:235`),
and the rest are `usize`. So the v1 block is **internally coherent** — it describes
a five-scalar-field struct that really could be `Copy + Eq`.

Verified by compiling the exact shape:

```
v1 5-field shape compiles with Copy+Eq: OK
```

### What the source is today

`crates/rci-runtime/src/decoder.rs:522-534`:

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

So the delta is: **four added fields**, and **three removed impls**
(`Copy`, `Eq`, `PartialEq`). The impls are impossible *now* because `Vec<T>` is not
`Copy`, and `kernels::quantized::SelectionReport`
(`crates/rci-kernels/src/quantized.rs:38-39`) derives only `Debug, Clone,
Serialize` — no `Eq`. Removing them was therefore forced, not discretionary.

Regeneration at HEAD confirms this directly: 9 fields including
`kernels: Vec<SelectionReport>`, and no `Copy`/`Eq`/`PartialEq`.

## 2. Is it intentional?

**Yes — the impl removal is an intentional, recorded major-version break.** The
struct gained an owned vector (`kernels`), and with it the derive had to become
`Debug, Clone`. `docs/API_V2_REVIEW.md:24-26` already records the `Copy`,
`PartialEq` and `Eq` removal as intentional for exactly this reason: the type's
diagnostics now own a vector.

The four added fields are likewise deliberate: they carry the per-kernel selection
report, threading, and workspace accounting that the decoder needs.

**What is not intentional is the staleness itself.** `docs/api` is a v1 baseline.
v1 was captured from a five-field revision that predates the vector. It is a
*coherent capture of an earlier revision*, not a fabricated artifact.

## 3. Compatibility consequence

- **The `.txt` files are observations, not the contract.** `docs/API_POLICY.md:5`
  freezes the Rust source API. An observation the current compiler rejects cannot
  bind the source API, so the correct resolution is to regenerate the observation.
- **For callers of the shipped crate:** `QuantizedReport` is no longer `Copy`/`Eq`,
  so code that copied it implicitly or compared it with `==` breaks. That is a real
  breaking change, already covered by the 3.0.0 major bump and already documented in
  `API_V2_REVIEW.md`.
- **For anything reading the baseline:** the v1 file understates the type — five
  fields where nine exist. That is a documentation defect, corrected by
  regeneration.
- **Do not "fix" it by deleting API surface.** Option (b) — trimming the crate to
  match v1 — would remove real shipped functionality and 283 lines of
  `rci-runtime` surface. Regenerating the observation is the only correct direction.

## 4. Live defect found while doing this: CI cannot pass, and not for the obvious reason

`.github/workflows/public-api.yml:26` chooses the baseline directory by version:

```python
print("docs/api-v2" if version.startswith("2.") else "docs/api")
```

The workspace is `3.0.0`, so `startswith("2.")` is false and CI compares HEAD
against the **v1** baseline. v1 predates the vector, the K-quant formats and the HF
tokenizer modules, so this comparison can never pass regardless of the OpenSSL
issue. **A `3.` branch selecting a v3 baseline is missing.**

This is separate from, and in addition to, the regeneration itself. Regeneration
without fixing the selector would produce correct v3 snapshots that CI still never
reads.

## 5. A finding that changes the priority of this whole item

v2 **already records the correct shape.** For `QuantizedReport`:

| Comparison | diff lines |
|---|---|
| v1 → v2 | 9 |
| v2 → v3 | **0** |

v2 lists all nine fields including
`kernels: alloc::vec::Vec<rci_kernels::quantized::SelectionReport>`
(`docs/api-v2/x86_64-unknown-linux-gnu/rci-runtime.txt:457-465`) and no `Copy`/`Eq`
impls for the type. Confirmed on both targets.

So the P0-9 problem was never a missing change in the code, and never a defect in
v2. **The code was already correct and v2 already captured it.** The actual defect
was that CI consulted the *v1* baseline because of the selector at
`public-api.yml:26`. Regeneration was therefore necessary only to create a v3
directory that CI can be pointed at, not to correct any API observation.

That distinction matters for classification: this item is documentation and CI
plumbing, not implementation work.

## 6. Regeneration route (steps 4-5)

Two routes were proven viable offline; neither patches a dependency nor edits
`Cargo.lock`.

**Route 1 — the real pinned CLI.** `cargo-public-api 0.44.2` builds against a
genuine OpenSSL 3.5.9 prefix via `OPENSSL_DIR`; `openssl-sys 0.9.88` then reports
`version_number=30500090` (a 3.x lib) rather than the system 4.0.3. This uses the
same CLI version the baseline claims, so it is the highest-fidelity route.

**Route 2 — the `public-api 0.44.2` library directly**, with
`default-features = false` so `curl`/OpenSSL are not involved at all. Not a
lower-fidelity shortcut: at `22e995c` the CLI renderer and the library renderer
agreed on **26/26** files for both targets, and the official
`scripts/public_api_snapshot.py` reproduces `docs/api-v2` exactly at its import
commit (**26/26**).

**Commands (Route 2, simplest):**

```bash
cd /tmp/pa-verify && CARGO_NET_OFFLINE=true cargo build --release --offline
cd /root/.openclaw/workspace/coordinator/JXAI4 && \
  env -u RUSTFLAGS -u RUSTDOCFLAGS -u CARGO_ENCODED_RUSTFLAGS -u CARGO_ENCODED_RUSTDOCFLAGS \
  CARGO_NET_OFFLINE=true CARGO_TARGET_DIR=/tmp/pa-head2-target \
  python3 scripts/public_api_snapshot.py \
    --renderer /tmp/pa-verify/target/release/<binary> \
    --output-directory /tmp/api-head2
```

**Expected `rci-runtime.txt` diff:** the four added `QuantizedReport` fields and the
three removed impls, plus the new `hf_tokenizer`/`tokenizer_sidecar` modules. If any
*other* file changes, stop and account for it before accepting.

**Totals measured at HEAD across both targets:** 339 changed lines vs `docs/api-v2`,
776 vs `docs/api`. 20/26 files differ from v2, 22/26 from v1. Both targets identical.

## 7. Unverified, stated plainly

- **v1's true generating revision.** Its fingerprint belongs to `bac79680`
  (tag `v1.0.0`), which is **absent** from this repository's object database: the
  history is squashed to 50 commits with root `89ecc3a`. v1 is therefore
  **non-reproducible here** — which is why the earlier "provably corrupt" claim was
  unfounded, not merely imprecise.
- **aarch64 execution.** The aarch64 snapshots are cross-generated; no ARM hardware
  run was performed.
- **Steps 4-5 sign-off** is an owner/reviewer action.
- `docs/api-v2/README.md` still names `89ecc3a` although its bytes match `23ac3dd`
  (26/26): stale prose, not stale data.

## Blocker, stated precisely

**Resolved.** The `curl-sys`/OpenSSL 4.0.3 incompatibility was worked around
without weakening verification: the pinned `cargo-public-api 0.44.2` was built
against a genuine OpenSSL 3.5.9 prefix, and a pure-library rendering agreed
**26/26 files** with it, with `report.json` byte-identical. `Cargo.lock` was not
modified and no dependency was patched.

`docs/api-v3/` now exists with 26 files, `--check` passes against it, and
`public-api.yml` selects it for `3.0.0` while still selecting `docs/api` for 1.x
and `docs/api-v2` for 2.x.
