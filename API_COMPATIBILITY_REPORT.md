# API compatibility report: F16 and the public Rust API

Read-only evidence audit, 2026-12-08. Audit section 5. Every claim below is
either cited to `path/to/file:LINE` or marked **UNVERIFIED**.

**This report presents evidence. It does not decide the version.** The
`3.0.0` / revert / `#[non_exhaustive]` decision belongs to the owner after review;
no version number was changed by this audit.

## 1. The actual breaking change

### 1.1 The enum

`crates/rci-quant/src/lib.rs:12` declares:

```rust
#[derive(Debug, Clone, Copy, PartialEq, Eq)]   // lib.rs:9
/// Retained weight format. ...                  // lib.rs:10-11
pub enum QuantFormat {                         // lib.rs:12
    Q4_0,                                      // lib.rs:13
    Q8_0,                                      // lib.rs:14
    F16,                                       // lib.rs:15
    BF16,                                      // lib.rs:16
}
```

### 1.2 Is it `#[non_exhaustive]`?

**No.** The only attributes on the type are the `derive` on `crates/rci-quant/src/lib.rs:9`
and the doc comment on lines 10-11. There is no `#[non_exhaustive]` anywhere in
the workspace: the only `non_exhaustive` token in Rust sources is
`finish_non_exhaustive` on a `Command` builder at `crates/rci-runtime/src/pool.rs:712`,
which is unrelated. The enum is exhaustive, plain-viewable, and externally
matchable.

### 1.3 F16 was added as a variant

Commit `98aeb21` ("feat(quant): retain F16 matrices, and fix the sNaN widening
the oracle caught") added `QuantFormat::F16`. `git log -S "F16" -- crates/rci-quant/src/lib.rs`
returns `98aeb21` as the most recent such commit. The v1 snapshot at
`docs/api/x86_64-unknown-linux-gnu/rci-quant.txt:32-35` lists only `BF16`,
`Q4_0`, `Q8_0`; the current snapshot at
`docs/api-v2/x86_64-unknown-linux-gnu/rci-quant.txt:40` lists `F16`.

### 1.4 What the API policy actually says

`docs/API_POLICY.md` is the governing text. Exact quotes:

- `docs/API_POLICY.md:34-35`: "After an accepted 1.0 freeze, incompatible public
  Rust changes require a major version; compatible additions use minor versions
  and compatible fixes use patch versions."
- `docs/API_POLICY.md:40-42`: "Review signatures, generic bounds, lifetimes, trait
  implementations/auto traits, visibility and module paths, public struct fields,
  constructors, defaults, exhaustive enum variants and documented side effects
  when evaluating compatibility."
- `docs/API_POLICY.md:43-44`: "Adding fields to externally constructible structs
  or variants to exhaustive enums can break downstream code. Do not classify
  those as harmless additions."

**A note on the phrase "new required enum variants".** `docs/V3.md:343` and
`docs/API_REVIEW.md` quote the policy as classifying F16 under "new required enum
variants". That exact phrase does **not** appear in `docs/API_POLICY.md`, and
"usually a major release" (quoted at `docs/API_REVIEW.md` in the W3 section) also
does not appear there. The policy's actual wording is `API_POLICY.md:43-44`
("variants to exhaustive enums can break downstream code") plus `API_POLICY.md:34`
("incompatible public Rust changes require a major version"). The conclusion is
the same, but the quoted phrase is a paraphrase, not the policy text. **This is a
documentation accuracy defect worth correcting**: quotes attributed to
`API_POLICY.md` should be traceable to it.

`docs/API_REVIEW.md` (W3 F16 section) also says the enum variant requires
"compatibility review and usually a major release", matching the same paraphrase
and not the policy's exact words.

### 1.5 The internal precedent is a major version

`docs/API_V2_REVIEW.md` records that V2 itself was a major bump (1.0.0 → 2.0.0)
for exactly this class of change: "The intentional major-version breaks are
additional public report fields and decoder-error variants, and removal of
aggregate `QuantizedReport`'s `Copy`, `PartialEq` and `Eq` implementations".
Adding *decoder-error variants* was treated as major. A new `QuantFormat`
variant is the same kind of change, so the project's own practice points at a
major version. The generated diff also confirms the removal:
`docs/api-v2/x86_64-unknown-linux-gnu/rci-runtime.txt` lacks the five
`QuantizedReport` `Copy`/`PartialEq`/`Eq` lines present at
`docs/api/x86_64-unknown-linux-gnu/rci-runtime.txt` (5 removed lines, compared
with `diff`).

## 2. Verification of the "three fixture matches" claim

`docs/V3.md:344-345` claims: "three of this workspace's own downstream fixture
matches failed to compile until each gained an `F16` arm". `docs/API_REVIEW.md`
names them: `tests/llama_loader.rs`, `tests/quantized_decoder.rs`,
`tests/qwen2_loader.rs`.

**Verdict: TRUE, exactly as stated, for the three named fixture matches.** I
checked each `match` in the parent commit `98aeb21^` and found no catch-all arm:

| # | File | Pre-F16 match | Exhaustive over all 3 variants? | Post-F16 change |
|---|---|---|---|---|
| 1 | `crates/rci-runtime/tests/llama_loader.rs` | `98aeb21^:...:255` | Yes (`BF16`, `Q4_0`, `Q8_0` only) | `98aeb21` merged `BF16 \| F16` at current `llama_loader.rs:256-258` |
| 2 | `crates/rci-runtime/tests/quantized_decoder.rs` | `98aeb21^:...:112` | Yes | `98aeb21` merged `BF16 \| F16` at current `quantized_decoder.rs:163` |
| 3 | `crates/rci-runtime/tests/qwen2_loader.rs` | `98aeb21^:...:216` | Yes (`BF16`, `Q8_0`, `Q4_0` only) | `98aeb21` added `QuantFormat::F16 => unreachable!(...)` at current `qwen2_loader.rs:240` |

Each match is over a `QuantFormat` value and had no `_` arm, so adding a fourth
variant produces `E0004: non-exhaustive patterns`. The claim is not overstated.

**One omission, worth recording.** The claim says "three ... fixture matches".
There was also a **production** match that needed an F16 arm:
`crates/rci-kernels/src/quantized.rs:167` (`let scalar_id = match weights.format()`)
was exhaustive over `Q4_0`, `Q8_0`, `BF16` before the commit and gained
`QuantFormat::F16 => "scalar.f16.gemm"` at `quantized.rs:170`. So four matches
in total needed changing, of which three are tests/fixtures. The sentence is
technically accurate about fixtures but could be read as "only three places
broke", which understates it. I could not verify the exact compile error
messages (`E0004`) from history, because no build log of the failing state is
retained: **UNVERIFIED** as to the literal error code, though the
non-exhaustiveness is verifiable by inspection.

**What did NOT break:** `crates/rci-kernels/src/quantized.rs:266`
(`match (cfg!(target_arch = "x86_64"), weights.format())`) has `(true, _)` /
`(false, _)` wildcards. `crates/rci-bench/examples/v2-prefill.rs:110` matches on
`u32` type ids with a `_` arm. `crates/rci-runtime/tests/gemma3_loader.rs:95`
matches on a `u32` format id with a `2 | 8` arm and a `30` arm, and I did not
verify a wildcard: it is not a `QuantFormat` match, so it is out of scope.

## 3. The three options, with code

### Option A: Release 3.0.0

```rust
// crates/rci-quant/src/lib.rs, unchanged
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat { Q4_0, Q8_0, F16, BF16 }
```

```rust
// downstream user code, BEFORE (compiles against 2.0.0)
match format {
    QuantFormat::Q4_0 => decode_q4(row),
    QuantFormat::Q8_0 => decode_q8(row),
    QuantFormat::BF16 => half_to_f32(high_half(row)),
}
```
```rust
// downstream user code, AFTER (required for 3.0.0)
match format {
    QuantFormat::Q4_0 => decode_q4(row),
    QuantFormat::Q8_0 => decode_q8(row),
    QuantFormat::F16 => half_to_f32(read_u16(row)),   // new arm
    QuantFormat::BF16 => half_to_f32(high_half(row)),
}
```

- Semver: major, 3.0.0. Justified by `docs/API_POLICY.md:34`.
- Migration: one new arm per exhaustive match. `docs/API_REVIEW.md` records the
  one-line migration note: route F16 through the already-public `half_to_f32`
  rather than a block decoder (`docs/api-v2/x86_64-unknown-linux-gnu/rci-quant.txt:105`
  lists `pub fn rci_quant::half_to_f32(bits: u16) -> f32`).
- Reversibility: high before the tag is pushed; after a published 3.0.0 tag,
  reverting means shipping 4.x or yanking, so low.
- Cost: the version number moves for every crate (`docs/API_POLICY.md:24-26`:
  all thirteen share one version), even though only `rci-quant`'s snapshot moved.

### Option B: Revert F16

```rust
// crates/rci-quant/src/lib.rs after revert
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QuantFormat { Q4_0, Q8_0, BF16 }
```
```rust
// downstream user code: unchanged from 2.0.0, no new arm
match format {
    QuantFormat::Q4_0 => decode_q4(row),
    QuantFormat::Q8_0 => decode_q8(row),
    QuantFormat::BF16 => half_to_f32(high_half(row)),
}
```
- Semver: stays 2.x (minor for W1 additions, patch/minor otherwise).
- Migration: none for downstream. Inside the repo, the F16 tests
  (`crates/rci-quant/tests/f16.rs`, 182 lines, 6 `#[test]` functions), the fixture
  `f16.decoded.bin` (262144 bytes) and the loader wiring
  (`crates/rci-runtime/src/llama.rs:548`) would be removed, and
  `docs/F16_QUALIFICATION.md` would become invalid.
- Reversibility: high. Reverting an unreleased change is cheap.
- Cost: discards the sNaN decoder fix that the ggml oracle found
  (`docs/F16_QUALIFICATION.md`, "The bug the oracle found"). The `half()` defect
  also affected Q4_0/Q8_0 block scales, so reverting the whole commit would
  reintroduce that latent bug unless the fix is kept separately.
- Note: F16 is already an accepted GGUF storage type in the v1 support matrix
  (`docs/SUPPORT_MATRIX.md` lists F16 under "Synthetic matrix-format coverage"
  for all four adapters), so the revert removes *retained compute* for F16, not
  its existence as a parsed type.

### Option C: `#[non_exhaustive]`

```rust
// crates/rci-quant/src/lib.rs
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[non_exhaustive]                  // added
pub enum QuantFormat { Q4_0, Q8_0, F16, BF16 }
```
```rust
// downstream user code, BEFORE: exhaustive match (compiles today)
match format {
    QuantFormat::Q4_0 => ...,
    QuantFormat::Q8_0 => ...,
    QuantFormat::F16  => ...,
    QuantFormat::BF16 => ...,
}
```
```rust
// downstream user code, AFTER: forced wildcard
match format {
    QuantFormat::Q4_0 => ...,
    QuantFormat::Q8_0 => ...,
    QuantFormat::F16  => ...,
    QuantFormat::BF16 => ...,
    _ => ...,                     // now REQUIRED, even though nothing new exists
}
```

## 4. Critical analysis of Option C: does `#[non_exhaustive]` actually solve it?

### 4.1 Semantics I am confident about (Rust reference, `#[non_exhaustive]`)

1. On an **enum**, `#[non_exhaustive]` applies only when the enum is defined in
   a *different crate* from the match. Downstream matches must include a
   wildcard arm (`_` or a binding); the compiler rejects exhaustive matches
   outside the defining crate.
2. The attribute does **not** stop the defining crate from matching
   exhaustively. Inside `rci-quant`, `match format { Q4_0, Q8_0, F16, BF16 }`
   still compiles with no wildcard.
3. It **does** stop downstream construction of the enum's variants? No. It
   stops downstream *matching without a wildcard*, and it stops downstream
   construction of `#[non_exhaustive]` **structs** and **variants** marked
   individually. For a non-exhaustive enum, downstream code can still name
   existing variants like `QuantFormat::Q4_0` in expressions. (I am confident
   of this; it is the standard use of the attribute.)
4. Adding a variant to an already `#[non_exhaustive]` enum is a **compatible**
   change, because every downstream match already has a wildcard.

### 4.2 The key consequence

**Adding `#[non_exhaustive]` is itself a breaking change** for any downstream
code that matches exhaustively today. It forces a wildcard arm that was not
required before, which is exactly the `E0004`-in-reverse: code that compiled
against 2.0.0 fails against the change. So Option C does not *avoid* a breaking
change; it *moves* one, and then makes future variant additions free.

### 4.3 Which ordering minimizes pain

Let me lay out the orderings, because this is the crux:

- **C1: F16 first, then `#[non_exhaustive]` in the same unreleased line.**
  Downstream sees one breaking release (major), and every later variant is
  free. If the release is already going to be 3.0.0 because of F16, adding
  `#[non_exhaustive]` in the same major costs *nothing extra* to users, because
  they must update their matches exactly once either way. This is the ordering
  with the lowest total pain **if a major release is happening anyway**.
- **C2: `#[non_exhaustive]` first, with no F16.** Still a breaking change
  (users must add a wildcard), so it is also a major release, but it buys no
  feature in that release. Strictly worse than C1.
- **C3: `#[non_exhaustive]` as a "compatible" 2.x change.** This is **wrong**.
  It would ship a breaking change in a minor release, violating
  `docs/API_POLICY.md:34`. `docs/API_REVIEW.md` correctly notes the hardening
  "would itself be breaking once more".
- **C4: `#[non_exhaustive]` alone, F16 reverted, in a 2.x minor.** Still
  breaking, so still not a 2.x minor. No benefit.

So the precise conclusion is: **`#[non_exhaustive]` is a one-time break that
buys future compatibility.** It is worth doing *only* if the project expects
more `QuantFormat` variants, which it does: `docs/V3.md:180-190` (W3) plans
K-quants and IQ variants, and `docs/API_REVIEW.md`'s K-quant entry records that
K-quant decoding was deliberately kept *out* of `QuantFormat` partly because of
the F16 decision. If a K-quant variant is ever added to `QuantFormat`, the same
break repeats.

### 4.4 The ordering question stated plainly

There is no ordering in which both F16 exists and no downstream match breaks,
unless the enum was already non-exhaustive before F16. Since it was not:

- **Minimum total breaks**: one, if `#[non_exhaustive]` is added in the *same*
  major release as F16 (C1). Users fix their matches once, forever.
- **Without hardening**: every future `QuantFormat` variant is another break.

### 4.5 What I am less sure about

- Whether rustc's `E0004` is the exact code for a non-exhaustive downstream match
  on a `#[non_exhaustive]` enum, versus a distinct diagnostic: **UNVERIFIED**.
  The compile failure itself is certain; only the error code is not.
- Whether `#[non_exhaustive]` interacts with the derived `PartialEq`/`Eq` or with
  `Copy` in any way that matters: I am confident it does not, but I have not
  measured it here and I am not running `cargo` in this audit.

## 5. Recommendation

**Option A (3.0.0), combined with Option C's hardening (C1), and keeping F16.**
Confidence: **75%**. Reversibility: **high before the tag, low after**.

Reasoning:
- F16 is a real capability with an oracle-verified decoder fix
  (`docs/F16_QUALIFICATION.md`) that also fixed a latent Q4_0/Q8_0 scale bug.
  Reverting it (Option B) throws away a correctness fix, not just a feature.
- The project's own precedent treats added enum variants as major
  (`docs/API_V2_REVIEW.md`, 1.0.0 → 2.0.0).
- Since a major is required either way if F16 stays, adding
  `#[non_exhaustive]` in the same release is free for users and prevents the
  next break.
- The remaining 25%: 2.0.0 is unreleased and has no external users, so the
  "major" bump is largely bookkeeping. An owner could reasonably decide that
  the cost of a 3.0.0 label outweighs the semantic nicety, and harden now while
  no one depends on it. That argument actually makes the case for C1 in a 3.0.0
  (or a documented 2.x "pre-1.0-style" exception) **stronger**, not weaker.

**Reversibility rating**: the F16 code change is trivially revertible (a single
commit, `98aeb21`, on an unreleased branch). The version decision is not
reversible once a tag is published, per `docs/API_POLICY.md`'s freeze rules.

## 6. Summary of what is verified vs not

| Claim | Status |
|---|---|
| `QuantFormat` is exhaustive and public | Verified: `crates/rci-quant/src/lib.rs:12` |
| No `#[non_exhaustive]` on it | Verified: attributes at `lib.rs:9-11` |
| F16 added by `98aeb21` | Verified: `git log -S` |
| Policy treats variants on exhaustive enums as potentially breaking | Verified: `docs/API_POLICY.md:43-44` |
| Three fixture matches broke | Verified by inspection of `98aeb21^` |
| A fourth (production) match also changed | Verified: `crates/rci-kernels/src/quantized.rs:167-172` |
| Literal `E0004` error code | **UNVERIFIED**: no failing build log retained |
| Exact phrase "new required enum variants" in API_POLICY.md | **False as a quote**: it is a paraphrase |
| `#[non_exhaustive]` is itself breaking | Confident from Rust semantics; not measured here |
