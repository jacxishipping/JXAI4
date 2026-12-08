# V2 vs V3 migration

Read-only evidence audit, 2026-12-08. Audit section 7. Every claim is cited to
`path/to/file:LINE` or marked **UNVERIFIED**.

Short version: **there is nothing to migrate from.** V2 was never released, so
"migration" here means *internal churn on an unreleased line*, not a user-facing
upgrade. The interesting question is not how to migrate but what V3 must still do
before it can become the default.

## 1. V2 is unreleased: the evidence

| Evidence | Location |
|---|---|
| Workspace version is `2.0.0` | `Cargo.toml:20` (`version = "2.0.0"`) |
| Changelog heading says unreleased | `CHANGELOG.md:3`: `## 2.0.0 — Unreleased` |
| "This is not an accepted stable release" | `CHANGELOG.md:24` |
| No git tag exists | `git tag -l` returns empty; `git describe --tags` fails with "No names found"; `.git/packed-refs` contains only `refs/remotes/origin/main` |
| The only tag ever mentioned is v1.0.0 | `docs/API_POLICY.md:3-4`: "accepted and published at tag `v1.0.0`, commit `bac79680...`" |
| Publication not approved | `docs/V3.md` preconditions: "2.0.0 publication has not been approved." |

The v1.0.0 tag is *not present in this checkout* either. It is referenced by
document and lives in the original `jacxishipping/JXAI2` repository
(`docs/V2.md`: "this historical commit is not part of the imported JXAI4 history").
So this repository has **zero tags of any kind**.

### 1.1 What "migration" means when there are no external users

Since V2 never shipped, no downstream code can be matching on the 2.0.0
`QuantFormat` or depending on 2.0.0 error contracts. Migration is therefore:
- **Internal**: updating this workspace's own tests/fixtures/examples (which is
  exactly what `98aeb21` did to four matches; see `API_COMPATIBILITY_REPORT.md`).
- **Notional**: writing the migration note a future user would need if 2.0.0 *were*
  published, so that 3.0.0's notes are correct in advance.
- **Version hygiene**: deciding which number the eventual first V3-era release
  carries, which is the owner's decision, not a migration in the data sense.

There is no serialized data format, no on-disk model format, and no in-memory layout
guarantee to migrate: `docs/API_POLICY.md` says there is "no ... serialized
in-memory tensor layout" compatibility, and GGUF is an external read-only format.

## 2. V2 capabilities

From `docs/V2.md` and `docs/V2_STATUS.md`:

- Typed Q4_0/Q8_0 projection dispatch with scalar fallback and guarded AVX2/NEON
  packed microkernels.
- Shared scoped compute contexts with bounded threads and aggregate scratch limits
  (`ComputeConfig`, `ComputeContext`, `KernelPolicy`).
- Final/all-row logits APIs (`decoder::LogitsMode`), generation-oriented prefill,
  zero-copy owned head reshapes, opt-in reusable decoder temporaries.
- SIMD Q8_0 and Q4_0 GEMV below `OUTPUT_TILE` (`crates/rci-kernels/src/simd/`, ADR-013, ADR-018).
- Threaded block-cache attention (`online::compute_threaded`, ADR-025).
- Kernel/runtime/executor/admission tests, an external unchanged-v1 benchmark
  adapter, frozen-corpus tooling, alternating native collection.
- Per-platform 2x prefill gates, decode-regression, numerical/provenance/noise
  gates, a fail-closed source-bound release verifier (`verify_v2_release.py`).
- Reviewed Linux-generated API snapshots for both targets (`docs/api-v2`).
- Manual v2 preparation/publication tooling (`publish-v2-source-release.yml`).

## 3. Existing API contracts (the 2.0.0 baseline)

Measured from `docs/api-v2/x86_64-unknown-linux-gnu/*.txt` versus the v1 baseline in
`docs/api/`:

| Crate | v1 lines | v2 lines | Added | Removed |
|---|---:|---:|---:|---:|
| rci-attention | 286 | 290 | 4 | 0 |
| rci-bench | 236 | 236 | 0 | 0 |
| rci-core | 1 | 1 | 0 | 0 |
| rci-gguf | 152 | 152 | 0 | 0 |
| rci-hardware | 144 | 144 | 0 | 0 |
| rci-kernels | 491 | 587 | 96 | 0 |
| rci-memory | 276 | 276 | 0 | 0 |
| rci-model | 247 | 247 | 0 | 0 |
| rci-quant | 93 | 105 | 12 | 0 |
| rci-runtime | 1498 | 1718 | 225 | 5 |
| rci-scheduler | 1 | 105 | 104 | 0 |
| rci-tensor | 259 | 260 | 1 | 0 |
| rci-tokenizer | 487 | 487 | 0 | 0 |

The five removals are all `QuantizedReport`'s `Copy`, `PartialEq`, `Eq`,
`eq` and `StructuralPartialEq`, documented as an intentional major break in
`docs/API_V2_REVIEW.md`. Note that this v1→v2 comparison is the *released* baseline
against the *unreleased* 2.0.0; the F16 addition is on top of that (see
`API_COMPATIBILITY_REPORT.md`).

`docs/API_V2_REVIEW.md` records five crates with changed signatures
(`rci-kernels`, `rci-quant`, `rci-runtime`, `rci-scheduler`, `rci-tensor`) and
eight unchanged.

## 4. V3 feature completeness

V3 is a plan (`docs/V3.md`, 409 lines) with a status file (`docs/V3_STATUS.md`)
covering **W1 only**. As of this audit:

| Workstream | State | Evidence |
|---|---|---|
| W1 generation/sampling | **Implemented and locally verified** | `docs/V3_STATUS.md`; `crates/rci-runtime/src/sampling.rs`, `streaming.rs`; 14 sampling + 17 streaming tests |
| W2 text/chat coverage | **Not done** (research brief only) | `docs/W2_RESEARCH.md`; last commit `07e240f` |
| W3 format capacity (F16) | **Done** | `98aeb21`; `docs/F16_QUALIFICATION.md` |
| W3 format capacity (K-quants) | **Decode done, loader not wired** | `23ac3dd`, `crates/rci-quant/src/kquant.rs`; `docs/API_REVIEW.md` K-quant entry; `docs/V3_COMPLETION_REPORT.md` says loader wiring needs a public `DecoderWeight` variant |
| W3 quantized activations | **Not done** | no opt-in activation-quantization path found |
| W4 MoE | **Not started, blocked** | `docs/V3_COMPLETION_REPORT.md`: no MoE checkpoint on this host |
| W5 fused multi-sequence | **Not started, blocked** | needs named hardware + p50/p99 latency |
| W6 hardware breadth | **Not started** | AVX-512 feasible on this host; SVE and multi-NUMA not |
| W7 qualification depth | **Partial** | fuzz targets added (`9ff436d`), `verify_v3_release.py` added (`0590b06`, `ba133c4`), API gate fix `197edfd`, unsafe inventory `cd381ea` |

So V3 is roughly **2 of 7 workstreams complete** (W1, and W3's decoding half), and
several are blocked by missing hosts or checkpoints rather than by effort.

## 5. Breaking changes V2 → V3

Cumulative, from the reviewed snapshots and the API review:

1. **`QuantFormat::F16` added** to an exhaustive public enum
   (`crates/rci-quant/src/lib.rs:15`). The headline break. See
   `API_COMPATIBILITY_REPORT.md`.
2. **`rci_quant::kquant` public module added** with `decode_q4_k`, `decode_q6_k`
   and constants. `docs/API_REVIEW.md` correctly argues this is *compatible*:
   you cannot exhaustively match a module namespace.
3. **`QuantFormat::is_scalar_float` and `short_name` added** (inherent methods;
   compatible additions).
4. **`QuantMatrix::decode_block` and `row_payload` added** (compatible).
5. **`half_to_f32` public** (compatible; already existed internally).
6. **W1's `rci_runtime::sampling` and `streaming` modules** (+167 lines each target,
   no removals) - compatible additions per `docs/V3_STATUS.md`.

**Pending breaks not yet landed**: `docs/V3_COMPLETION_REPORT.md` notes a
K-quant loader wiring needs a public `DecoderWeight` variant, "which is public and
therefore also breaking". That would be a second breaking change under the same
major-bump decision.

## 6. Data / model / config compatibility

| Surface | Compatibility | Evidence |
|---|---|---|
| GGUF model files | **Read-compatible.** F16 is already an accepted storage type in `docs/SUPPORT_MATRIX.md`; K-quants decode but do not yet load. | `docs/SUPPORT_MATRIX.md`, `docs/API_REVIEW.md` |
| Checkpoint identities | **Immutable.** Seven v1 identities retained byte-for-byte. | `docs/COMPATIBILITY_REGISTRY.md`; `docs/compatibility.json:326` (`"schema_version": 2`) |
| Catalogue JSON schema | **Separate from semver**, currently schema 2. A breaking field change increments it with migration notes. | `docs/API_POLICY.md` ("JSON and external assets") |
| Config types | **Breaking in 2.0.0** (`PoolConfig::max_payload_bytes` now required). V3 changes are additive so far. | `docs/IMPLEMENTATION_STATUS.md` (M1 aggregate pool entry); `docs/api-v2` |
| In-memory tensor layout | **Not a compatibility surface at all.** | `docs/API_POLICY.md` |

## 7. Migration complexity

- **For a downstream user of 2.0.0 (hypothetical, since it is unreleased)**: low
  to moderate. The F16 break is one arm per exhaustive match; the
  `QuantizedReport` `Copy`/`Eq` removal is a borrow/clone change. Both are
  mechanical. `docs/API_V2_REVIEW.md` records the exact migration steps.
- **For this workspace**: already done for F16 (four matches, `98aeb21`). The
  K-quant loader wiring will repeat it when the `DecoderWeight` variant lands.
- **For the release process**: high. `docs/V2.md`'s release acceptance requires a
  full evidence bundle (11 named gates plus performance matrices on two platforms),
  and `docs/V2_STATUS.md` shows most of it is pending. V3 adds 7 more gates
  (`docs/V3.md:308-318`).

## 8. Comparing strategies

### A. Immediate V3 replacement

Ship 3.0.0 as soon as V3's code lands, superseding V2.

- Pros: one version line; no dual maintenance; the V2 acceptance gates are largely
  blocked on hardware anyway (`docs/V3.md` preconditions).
- Cons: V3 has unqualified workstreams (W4, W5, W6 untouched), and 3.0.0 would ship
  without the 2x performance gate that V2 itself has not passed. That would repeat
  V2's problem at a higher number.
- Precedent: `docs/V3.md` precondition 2 explicitly allows the owner to
  "supersede the remaining V2 gates and record that decision", so this is an
  allowed path, but it requires an explicit owner record.

### B. Gradual migration

Keep 2.0.0 as the working line; land V3 workstreams as they qualify; bump to
3.0.0 only at the point where the reviewed diff and performance gates are both
ready.

- Pros: matches `docs/API_POLICY.md` ("the version is decided by the reviewed
  snapshot diff at release time"); keeps the release honest; allows a 2.x minor if
  every change turns out compatible (F16 reverted or hardened).
- Cons: no external users exist, so gradualness buys no user stability; it costs
  time.

### C. Parallel V2/V3 support

Maintain a 2.x branch and a 3.x branch simultaneously.

- Pros: only makes sense with real users on 2.x.
- Cons: **there are none.** V2 is unreleased (`CHANGELOG.md:3`). Maintaining two
  lines for zero users is pure cost. Also `docs/API_POLICY.md`: "All thirteen
  packages currently share one workspace version and release together", so a
  parallel line would mean a second workspace or a branch with a frozen lockfile.

## 9. Recommendation

**Strategy B (gradual), with an explicit owner record if the V2 performance gates
are to be superseded.** Confidence: **80%**. Reversibility: **high** while no tag
exists.

Rationale:
- The V2 gates are genuinely blocked on hardware (`docs/V2_STATUS.md`), not on
  code, so waiting for them indefinitely is not a real plan.
- But shipping 3.0.0 without them would make the version claim worse, not better.
  `docs/API_POLICY.md` is explicit that "An API policy document, generated API
  HTML, clean compiler output or green test run alone does not establish that
  these release gates are complete."
- Because there are no users, the *only* thing a version bump buys is semantic
  honesty. That argues for taking the major bump (Option A in
  `API_COMPATIBILITY_REPORT.md`) but not for rushing the tag.

### 9.1 Minimum requirements for V3 to become default

1. **Resolve the F16/enum decision** and record it (major, revert, or
   `#[non_exhaustive]`). Owner decision.
2. **Regenerate and review the API snapshots** for the exact candidate on both
   target triples (`docs/V2.md` release acceptance; `scripts/public_api_snapshot.py`).
3. **Pass the V3 gate ledger** with `status: pass` for at least
   `native_x86_64`, `native_aarch64`, `memory_safety`, `parser_fuzz`,
   `api_review`, `checkpoint_qualification`, `quality`, `source_reproduction`
   (`docs/V3.md:313-318`), each with exact `source_commit`, `source_sha256` and
   a verified artifact.
4. **Provision the controlled performance host(s)** so `thread_scaling` and the
   2x prefill gate can actually run, or record an explicit owner supersession.
5. **Complete the release notes** listing every breaking change and its migration
   (`docs/API_POLICY.md` release review requirements).
6. **Owner approval to publish** (`docs/V2.md` publication automation).

Until 1-5 are true, the correct state is `2.0.0` unreleased, which is exactly what
`Cargo.toml:20` says today.

## 10. Verified vs unverified

| Statement | Status |
|---|---|
| V2 is unreleased, 2.0.0, no tag | Verified: `Cargo.toml:20`, `CHANGELOG.md:3`, `git tag -l` empty |
| v1.0.0 tag not in this checkout | Verified: `git tag -l` empty; referenced only in docs |
| V3 is partly implemented | Verified: `docs/V3_STATUS.md`, commit log |
| K-quant decode is bit-exact to ggml | Per `docs/V3_COMPLETION_REPORT.md`; not re-run in this audit (**UNVERIFIED** here, by design - this audit runs no cargo) |
| "Three fixture matches" claim | Verified true (see `API_COMPATIBILITY_REPORT.md` §2) |
| First V3 release will be 3.0.0 | **UNVERIFIED / undecided**: owner decision, and could be a 2.x minor if F16 is reverted |
| V3 performance gates can pass | **UNVERIFIED**: no qualification host |
