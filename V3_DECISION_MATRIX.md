# V3 decision matrix

Every unresolved decision, with evidence from this investigation. Confidence is
my own, not a measurement. Reversibility describes the cost of changing the
answer later.

Status legend: **EVIDENCED** = established by experiment or source in this audit;
**UNVERIFIED** = no local evidence.

---

## 0. Owner decisions (accepted 2026-12-08)

Seven directions were accepted by the owner as the basis for implementation.
They are recorded here as **decided**, with the dependencies, risks and open
questions each one carries. Implementation still requires approval of the plan
in `V3_IMPLEMENTATION_PLAN.md`.

| # | Decision | Status | Hinge |
|---|---|---|---|
| **A1** | Mistral tokenization: support llama.cpp **and** HF `tokenizers` as explicit, independently qualified modes. Never silently select; never assume token IDs interchangeable. | Decided | Mode must be declared in the asset catalogue, not inferred from file origin. |
| **A2** | F16: release **3.0.0** for the public API break, and add `#[non_exhaustive]` **in the same release**. | Decided | `#[non_exhaustive]` is itself breaking; it must ride the major bump. |
| **A3** | K-quant: integrate Q4_K and Q6_K decode into the **model loader**; validate on the three local Q4_K_M checkpoints plus independent reference outputs. | Decided | Only **one** of three checkpoints is loadable without new architecture work (see §A3 below). |
| **A4** | Hardware: CPU is the only qualified target. No CUDA/ROCm/Metal/AVX-512/SVE claims without implementations and tests. | Decided | Matches the existing absence of GPU code; no change needed to code. |
| **A5** | Gemma 3: keep the chat-template deliverable **blocked** until an authoritative template exists. | Decided | Blockers are assets, not implementation failures. |
| **A6** | MoE: **defer** qualification until a local checkpoint and test environment exist. | Decided | Keep strict rejection as the current correct behaviour. |
| **A7** | V2: continue **gradual migration**; do not remove V2 immediately. | Decided | V2 is unreleased, so this is release naming, not user migration. |

### Clarifications (2026-12-08, final)

Four questions raised by this plan were answered by the owner. They are
resolved, not open.

| Question | Resolution |
|---|---|
| **Qwen3 architecture** | **Deferred** to a separate task. Dolphin3.0 and Qwen3-4B-abliterated are **decode-only** validation targets; Codestral-22B is the **only** clean end-to-end loader target. Qwen3 must not become an implicit dependency of a tokenizer/quantization change. |
| **`#[non_exhaustive]` scope** | **Selective, documented.** Annotate only growth-prone enums representing extensible formats, architectures, backends or runtime capabilities. Closed domains stay exhaustive. Every new public enum must document its classification. Do **not** annotate all 66. |
| **HF tokenizer sidecar** | **Authorized, optional asset.** GGUF stays the primary artifact; `tokenizer.json` is a separately identified, hash-recorded sidecar. HF mode requires it. Missing/invalid sidecar is an explicit error, never a silent SPM fallback. **Sidecar presence must not select the profile** - the profile is explicit and validated against available assets. |
| **Codestral-22B cost** | **Accepted with caching.** Three validation levels: unit (synthetic, every change), decoder integration (small fixtures, every relevant change), full loader (Codestral, nightly/release gate). Pin the revision, cache artifacts, verify checksums, skip re-download when the pin is unchanged. |

Consequence recorded in `docs/API_POLICY.md`: "Keep `QuantizationFormat` narrow.
Document its intentional lag behind `QuantFormat`; do not add variants merely to
make the two enums identical."

### A2 clarified: selective adoption

The original A2 row above says "add `#[non_exhaustive]` in the same release". That
is now scoped: **29 of 66** enums, not all of them. Inventory in
`audit/NON_EXHAUSTIVE_INVENTORY.md`: 4 Tier-1 enums the release forces open, 25
Tier-2 enums selected by the rule, 37 left closed (27 error enums, 10 fixed
vocabularies).

This resolves the A2 "Uncertain" note below: the inclusion rule now exists and is
normative in `docs/API_POLICY.md`.

Each decision is expanded below with what it depends on, what could go wrong,
and what is still unknown.

### A1. Two tokenizer modes

**Depends on:** a mode field on `TokenizerProfile`
(`crates/rci-model/src/compatibility.rs:89`), which is currently a two-variant
exhaustive public enum (`LlamaSpm`, `Qwen2Bpe`) with **no**
`#[non_exhaustive]`. Adding modes for Mistral is therefore *the same class of
break* as A2, and must land in 3.0.0 too.

**Risk:** the mode must be stored, not inferred. Today the only signal is
`tokenizer.ggml.model`, and `load_llama_spm` hard-rejects anything that is not
`"llama"` (`crates/rci-runtime/src/llama_tokenizer.rs:117-121`). Inferring the
mode from file origin is exactly the silent selection the decision forbids.

**Uncertain:** whether HF-mode needs `tokenizer.json` shipped as a sidecar;
D9 currently scopes assets to GGUF-only (`crates/rci-gguf/src/lib.rs`). If HF
mode requires a sidecar, A1 and D9 conflict and the owner must choose.

**Resolved 2026-12-08:** sidecar authorized as an optional, separately identified
asset with a recorded SHA-256. GGUF remains primary; D9's GGUF-only scope is
relaxed to "GGUF plus optional tokenizer sidecar". Critically, **sidecar presence
does not select the profile** - the profile is explicit and validated.

### A2. 3.0.0 plus `#[non_exhaustive]`

**Depends on:** enumerating every growth-prone public enum. A workspace sweep
found **66 public enums and zero** carrying `#[non_exhaustive]`.

**Risk:** `#[non_exhaustive]` is **not** backward compatible for *existing
exhaustive matches* - adding it is itself a break. That is why the owner's
"same release" instruction is correct and must not be split.

**Uncertain:** how far to spread the annotation. Annotating all 66 enums would
be a large, partly gratuitous break; annotating only growth-prone ones is
defensible but needs a written inclusion rule. See Q6 in
`V3_IMPLEMENTATION_PLAN.md`.

**Resolved 2026-12-08:** selective adoption with a written rule; 29 annotated,
37 closed. See "A2 clarified" above and `docs/API_POLICY.md`.

### A3. K-quant in the loader

**Depends on:** three separate changes, only one of which is the decoder.

1. `QuantFormat` gains `Q4_K`/`Q6_K` (`crates/rci-quant/src/lib.rs:12`) - a
   public exhaustive enum, so this is another A2-class break.
2. `decode_block` takes `output: &mut [f32; 32]` **fixed at 32**
   (`crates/rci-quant/src/lib.rs:297`), and `decode`/`scale` assume a 32-element
   block with an f16 scale at bytes 0-1 (`:155-160`). K super-blocks are 256
   elements with different scale placement (`kquant.rs:42-44`).
3. The GGUF reader's `TensorType` accepts only Q4_0/Q8_0
   (`crates/rci-gguf/src/lib.rs:108`), so K tensors are rejected before decode.

**Risk - the finding that most affects planning:** the three local Q4_K_M
checkpoints are **not** three interchangeable validations.

| Checkpoint | Arch | Arch supported? | `tokenizer.ggml.model` | Loadable after A3? |
|---|---|---|---|---|
| `Dolphin3.0-Llama3.2-3B-Q4_K_M` | `llama` | **Yes** | `gpt2` | No - tokenizer rejected |
| `Codestral-22B-v0.1-Q4_K_M` | `llama` | **Yes** | `llama` | **Yes** - the only clean target |
| `mlabonne_Qwen3-4B-abliterated-Q4_K_M` | `qwen3` | **No** (`UnsupportedArchitecture`, `compatibility.rs:37-44`) | `gpt2` | No - arch rejected |

All three are genuinely Q4_K+Q6_K (measured: 168/29, 337/57, 216/37 tensors),
so they do validate decoder coverage - but only Codestral validates the loader.
`qwen3` is **not** in `supported_architectures()`
(`crates/rci-model/src/compatibility.rs:35`), and the Codestral file is 13 GB on
a 60 GB host.

**Uncertain:** whether the owner wants Qwen3 architecture support added (a new
architecture, not a quant task). Recommended: validate A3 on Codestral, treat the
other two as decode-only fixtures.

**Resolved 2026-12-08:** Qwen3 architecture support is **deferred** to a separate
task. Codestral is the only end-to-end loader target; the other two are decode-only.
A3 proceeds without Qwen3.

### A4-A7

No implementation dependency beyond what is already recorded in D4, D10, D7 and
D5. A4 and A6 require **no code change** - the correct behaviour already exists
(strict arch rejection at `compatibility.rs:37-44`).

---

## D1. Mistral tokenizer reference

| Field | Value |
|---|---|
| **Decision** | Which tokenizer is canonical for Mistral-family text |
| **Options** | (a) llama.cpp only; (b) HF `tokenizers` only; (c) both, explicit modes |
| **Evidence** | 84-text differential: 64 agree, 20 disagree (76.19%). All 4 published disagreements reproduce exactly. GGUF scores are all 0.0 (32005/32005). llama.cpp's adjacent pairs have no merge entry (215/215). Both segmentations concatenate to identical characters (83/84). Existing SPM decoder already reproduces llama.cpp 44/44 (`docs/W2_RESEARCH.md:273`). |
| **Advantages** | (c) serves both GGUF and HF-asset users and never silently changes IDs |
| **Disadvantages** | (c) doubles fixtures; needs an explicit mode in every report |
| **Compatibility** | (a) breaks HF-asset users; (b) breaks GGUF users; (c) breaks nobody |
| **Risks** | Silent mode selection would be worse than either single choice |
| **Effort** | Moderate: two merge drivers behind one interface + fixture per mode |
| **Recommendation** | **(c) both, selected by explicit configuration defaulting to asset origin** |
| **Confidence** | 80% |
| **Reversibility** | Easy - it is a configuration default |
| **Owner decision** | **Accepted as A1.** Mode must be *stored and validated*, never inferred. Implementation is coupled to `TokenizerProfile` gaining `#[non_exhaustive]` in 3.0.0. |

---

## D2. `V3.md:150` "SentencePiece" label

| Field | Value |
|---|---|
| **Decision** | Correct the label for Mistral |
| **Options** | (a) leave it; (b) relabel as BPE with SPM-style pre-tokenization; (c) remove the family qualifier |
| **Evidence** | `tokenizer.json` declares `model.type = BPE` with 58,980 merges; `tokenizer.ggml.model = 'llama'`; `tokenizer.ggml.pre` absent. The behavior is SPM-with-▁ but the algorithm is BPE. |
| **Recommendation** | **(b) relabel, keeping the nuance** - the objection is to the label, not the algorithm |
| **Confidence** | 95% |
| **Reversibility** | Easy |

---

## D3. F16 version consequence

| Field | Value |
|---|---|
| **Decision** | How to release the `QuantFormat::F16` addition |
| **Options** | A. Release `3.0.0`; B. Revert F16; C. `#[non_exhaustive]` in a separate reviewed change |
| **Evidence** | `crates/rci-quant/src/lib.rs:9-17` is an exhaustive public enum with no `#[non_exhaustive]` (verified at HEAD). Adding `F16` breaks exhaustive matches. `docs/API_POLICY.md:43` says breaking changes include "variants to exhaustive enums" - note the paraphrase "new required enum variants" used in `docs/V3.md:343` does **not** appear in the policy (verified). At `98aeb21^` I independently confirmed **four** exhaustive matches: three fixtures (`tests/llama_loader.rs:255`, `tests/quantized_decoder.rs:112`, `tests/qwen2_loader.rs:216`) **plus production** `crates/rci-kernels/src/quantized.rs:167` (scalar kernel selection). `docs/V3.md`'s "three downstream fixture matches" is accurate about fixtures but understates the blast radius. |
| **Key semantic point** | `#[non_exhaustive]` does **not** retroactively fix this: adding it is itself breaking for existing exhaustive matches. It only prevents *future* variants from breaking. So C is a forward-looking fix, not a fix for this release. |
| **Recommendation** | **A (`3.0.0`) with `#[non_exhaustive]` added in the same release** - the break is real (four sites, one production), and since V2 is unreleased with no external users, paying it once now buys free variant additions later |
| **Confidence** | 75% |
| **Reversibility** | Difficult after publication; easy now |
| **Owner decision** | **Accepted as A2.** Sweep found **66 public enums, zero** with `#[non_exhaustive]`, so the annotation's scope is itself a decision - see Q6. |

---

## D4. Hardware P0 targets

| Field | Value |
|---|---|
| **Decision** | Which backends are P0 for V3 |
| **Options** | CPU (x86-64, AArch64), CUDA, ROCm, Metal, Intel GPU, Vulkan |
| **Evidence** | This repo has CPU SIMD kernels only (AVX2/NEON). No GPU code, no GPU tests, no GPU hardware, no qualification hosts. V3 non-goals list GPU execution under ADR-002. |
| **Recommendation** | **CPU only as P0** (x86-64 + AArch64); everything else P2 or not-yet. See `HARDWARE_SUPPORT_MATRIX.md`. |
| **Confidence** | 90% |
| **Reversibility** | Easy to widen later; expensive to widen without hosts |

---

## D5. V2 supersession

| Field | Value |
|---|---|
| **Decision** | Does V3 supersede V2, or must V2 close first |
| **Options** | A. Immediate V3 replacement; B. Gradual migration; C. Parallel V2/V3 |
| **Evidence** | V2 is unreleased (`2.0.0`, no `v2.0.0` tag), so there are **no external users to migrate**. Five of eleven V2 acceptance gates are blocked on hardware/corpus. `docs/V3.md` records an owner override authorising W1 only. |
| **Recommendation** | **A/B hybrid**: since no users exist (verified: `git tag` is empty), "migration" is really *release naming*. Take the major bump for semantic honesty, but do not rush the tag - keep V2's hardware-blocked gates as `not_run` with reasons and an explicit owner record. See `audit/V2_V3_MIGRATION.md` §9. |
| **Confidence** | 80% |
| **Reversibility** | Easy before any tag |

---

## D6. Serving

| Field | Value |
|---|---|
| **Decision** | Reopen ADR-005 and add a server in V3? |
| **Options** | (a) stay SDK-only; (b) serve from core runtime; (c) separate `rci-serve` crate |
| **Evidence** | No HTTP code exists. `BatchQueue` (`crates/rci-runtime/src/batching.rs:71`) and cancellation (`crates/rci-runtime/src/cancellation.rs`) already provide the seam. W1 sampling and W5 fused batching are prerequisites for a useful server. |
| **Recommendation** | **(a) for V3.0; (c) if reopened later.** Building transport before sampling/batching produces a service that cannot sample or scale. See `SERVING_ARCHITECTURE.md`. |
| **Confidence** | 75% |
| **Reversibility** | Easy - a separate crate can be added anytime |

---

## D7. MoE priority

| Field | Value |
|---|---|
| **Decision** | Is MoE worth V3's largest risk? |
| **Options** | (a) MoE in V3.0; (b) MoE phased, not gating; (c) drop MoE, add dense families |
| **Evidence** | Zero MoE code. `llama.expert_count` is rejected at preflight (`crates/rci-runtime/tests/llama_loader.rs:102,111`). No MoE checkpoint locally; no frozen corpus. Depends on W3 loader integration, which is itself incomplete. |
| **Recommendation** | **(b) phased, non-gating**: keep strict rejection (done), build the expert FFN on a synthetic tiny MoE, gate real-checkpoint qualification on assets. See `audit/MOE_INVESTIGATION.md`. |
| **Confidence** | 80% |
| **Reversibility** | Easy while non-gating |

---

## D8. Quantization breadth for V3.0

| Field | Value |
|---|---|
| **Decision** | Which formats are required in V3.0 |
| **Options** | Minimum (Q4_K/Q6_K), plus IQ variants, plus FP8/INT8/INT4 |
| **Evidence** | `QuantFormat` (`crates/rci-quant/src/lib.rs:12`) = Q4_0, Q8_0, F16, BF16. K-quant scalar decoders exist (`kquant.rs:42-44`) but are **not integrated into the loader**; three local Q4_K_M checkpoints still do not load. No INT8/INT4/FP8/IQ support. |
| **Recommendation** | **Minimum only**: integrate Q4_K/Q6_K through the loader with reference fixtures. Defer IQ/FP8/INT8/INT4. |
| **Confidence** | 85% |
| **Reversibility** | Easy to add formats later |
| **Owner decision** | **Accepted as A3.** Correction to the earlier "blocked on a public `DecoderWeight` variant" claim: `DecoderWeight::Quantized` already wraps `OwnedQuantMatrix` (`crates/rci-runtime/src/decoder.rs:127-130`), whose `QuantFormat` is a field. **No new `DecoderWeight` variant is needed**; the real blockers are the 32-fixed decode buffer, the GGUF `TensorType` gate, and `ArchitectureId`. |

---

## D9. Model asset scope

| Field | Value |
|---|---|
| **Decision** | Minimum asset support for V3.0 |
| **Options** | (a) GGUF only; (b) GGUF + safetensors; (c) GGUF + HF sidecars |
| **Evidence** | Only GGUF is implemented (`crates/rci-gguf/src/lib.rs:169`). No safetensors reader exists. HF assets are used only by Python oracles. Automatic download is a non-goal. |
| **Recommendation** | **(a) GGUF only** for V3.0. See `MODEL_ASSET_COMPATIBILITY.md`. |
| **Confidence** | 85% |
| **Reversibility** | Easy |
| **Superseded for tokenizers (2026-12-08)** | The owner authorized option **(c) in a narrow form**: GGUF remains the primary artifact, plus an **optional `tokenizer.json` sidecar** identified by SHA-256. Safetensors remain out of scope. Sidecar presence does **not** select the tokenizer profile - see A1. Implementation: P0-4 in `V3_IMPLEMENTATION_PLAN.md`. |

---

## D10. Gemma 3 chat template

| Field | Value |
|---|---|
| **Decision** | How to close W2's D3 for Gemma 3 |
| **Options** | (a) obtain the gated asset; (b) infer from Gemma 2; (c) refuse and gate |
| **Evidence** | HF `google/gemma-3-270m-it` returns 401; the pinned llama.cpp templates tree has no Gemma 3 file; llama.cpp `/apply-template` returns ChatML (reproduced today); local GGUF carries no `chat_template`. |
| **Recommendation** | **(c) refuse, with an explicit error.** (b) would violate "do not invent or approximate authoritative templates". Unblock by supplying the asset. |
| **Confidence** | 90% |
| **Reversibility** | Easy once the asset exists |

---

## D11. Reference-revision update policy

| Field | Value |
|---|---|
| **Decision** | How to update pins without invalidating qualifications |
| **Options** | (a) ad hoc; (b) versioned pin registry + mandatory re-qualification; (c) never update |
| **Evidence** | `REFERENCE_REVISION` (`scripts/qualify_llama.py:18`) is hard-gated by `qualify_llama.py`, `compare_prefill.py`, `generate_qwen_fixtures.py`. It has never changed since introduction (`89ecc3a`). Each report embeds the revision. |
| **Recommendation** | **(b)**: a single registry, a bump = new pin + re-run + new report, old reports keep their recorded pin. Never silently reuse an old report under a new pin. |
| **Confidence** | 90% |
| **Reversibility** | Easy |

---

## D12. Numerical tolerance policy

| Field | Value |
|---|---|
| **Decision** | Tolerances per precision |
| **Options** | (a) bit-exact everywhere; (b) documented per-surface tolerances; (c) loose global tolerance |
| **Evidence** | Mistral logits already use 2e-5 absolute with f64 normalization (`docs/MISTRAL_GGUF.md:156`). F16 conversion is bit-exact 65,536/65,536 (`docs/F16_QUALIFICATION.md:75`). Gemma 3's GELU oracle differs in arithmetic from llama.cpp. |
| **Recommendation** | **(b)**: bit-exact wherever the reference is deterministic; a written justification wherever not. Never (c). |
| **Confidence** | 90% |
| **Reversibility** | Easy |

---

## Urgent vs can-wait

**Urgent** (block other work): D3 (version rule), D1/D2 (tokenizer reference and label), D11 (pin policy), D12 (tolerance policy).

**Can wait**: D6 (serving), D7 (MoE), D4 expansion beyond CPU.

**Implement first**: W2 Mistral text profile (loader policy + fixtures), then K-quant loader integration.

**Do not implement yet**: MoE real-checkpoint support, GPU backends, serving, IQ/FP8 formats, Gemma 3 chat golden tests (blocked on an asset).

---

## Investigation findings (final decision round, 2026-12-08)

Six focused questions were answered from source. Each finding is `path:line`
cited. These constrain the plan in `V3_IMPLEMENTATION_PLAN.md`.

### Q1. How tokenizer modes are selected, stored and validated

**Selected:** there is no mode field today. `load_llama_spm`
(`crates/rci-runtime/src/llama_tokenizer.rs:112`) is the only SPM entry and it
hard-requires `tokenizer.ggml.model == "llama"` (`:117-121`), an allowlist of
exactly 16 `tokenizer.*` keys (`:123-140`), `remove_extra_whitespaces` and
`clean_spaces` **false** (`:146-152`), and `tokenizer.ggml.pre == "default"`
(`:153-157`). Any deviation is `SpmLoadError::Unsupported`.

**Stored:** `TokenizerProfile { LlamaSpm, Qwen2Bpe }`
(`crates/rci-model/src/compatibility.rs:89-92`), reached through
`CheckpointIdentity::tokenizer: Option<TokenizerProfile>` (`:125`, accessor
`:178`). Serialized as `tokenizer_profile` in `docs/compatibility.json`
(`"llama_spm"`/`"qwen2_bpe"`/`null`) and emitted by
`crates/rci-model/examples/support/catalogue_json.rs:21`.

**Validated:** only as catalogue data. `null` is currently the honest value for
`tinymistral-248m-q8_0` and `gemma3-270m-q8_0` - meaning *unqualified*, not
*absent*. Nothing at runtime cross-checks the profile against the file.

**Consequence for A1:** adding modes = editing an exhaustive public enum =
same break class as A2. Must ship in 3.0.0.

### Q2. Does switching modes invalidate caches or change reproducibility?

**No cache exists to invalidate.** Tokenization is pure: `rand`, `SystemTime`,
`thread_rng` appear nowhere in `crates/rci-tokenizer/src/*.rs`, and there is no
on-disk tokenizer cache. The only caches in the workspace are KV/block caches
(`crates/rci-runtime/src/decoder.rs:438-440`, `crates/rci-attention/src/cache.rs`),
which are per-sequence and keyed on token IDs - so a mode switch changes *inputs*
but never leaves stale derived state.

**Reproducibility does change, and that is the point.** The 84-text
differential found 20 disagreements. Because a mode switch changes token IDs,
`smoke_first_id` changes too. **`smoke_first_id` is NOT in `IDENTITY_FIELDS`**
(`scripts/public_api_snapshot.py:15-18`), so a mode change would *silently* alter
smoke output without tripping the identity gate. The plan treats this as a P0 gap:
either add it to the gate or gate on the profile explicitly.

### Q3. Can model metadata declare tokenizer compatibility?

**Partly, and ambiguously.** The GGUF carries `tokenizer.ggml.*` but no field
declaring *which implementation* produced it. `general.architecture` is separate.
The catalogue's `tokenizer_profile` is the right place, but note it is inside
`IDENTITY_FIELDS` (`scripts/public_api_snapshot.py:15`) and `compare_identities`
raises on any change (`:32-36`) - so **filling the two `null`s is itself a
gated identity change** requiring a deliberate baseline update, not a quiet fix.

### Q4. Does K-quant integration need tensor-layout or architecture changes?

**Layout: yes, structurally.** `QuantFormat` already parameterizes geometry
(`block_elements`/`block_bytes`, `crates/rci-quant/src/lib.rs:31-45`), so a
256-wide format is expressible. But two 32-specific assumptions block it:

- `decode_block` writes to `&mut [f32; 32]` (`:297`) and validity uses
  `self.columns / 32` (`:300`). A 256-element super-block cannot use it unchanged.
- `scale()` reads an f16 at bytes `[0..2]` of every block (`:155-157`); Q4_K
  keeps its super-scale there but Q6_K puts `d` at `[208..210]` (`kquant.rs:96`).
  Blindly reusing `scale()` would decode garbage that still looks plausible -
  `kquant.rs:3-6` warns about exactly this.

`kquant.rs:8-12` states the module is **deliberately additive** and introduces
no `QuantFormat` variant. Wiring it in is the separate decision A3 takes.

**Architecture: no, for 2 of 3 checkpoints.** `ArchitectureId`
(`crates/rci-model/src/compatibility.rs:6`) already covers `Llama`, so Dolphin and
Codestral need no architecture work. **Qwen3 does** - `resolve()` rejects it
(`:37-44`) and `supported_architectures()` omits it (`:35`). This is a scope
boundary in A3, not a K-quant issue.

### Q5. Can 3.0.0 migration preserve existing V2 behaviour?

**Behaviourally yes; source-compatibility no.**

- *Behaviour is preserved:* the change list is additive at runtime (new formats,
  new modes); no numerical path is altered by annotating enums.
- *But workspace crates count as downstream.* `#[non_exhaustive]` on
  `ArchitectureId` forces a wildcard arm in `crates/rci-runtime/src/registry.rs:98`
  and `:148` (four-arm matches, now exhaustive). Similar matches exist for
  `DecoderWeight` (26 uses across `rci-runtime`), `QuantFormat` (72 uses across
  `rci-kernels`/`rci-quant`/`rci-runtime`/`rci-bench`) and `ArchitectureId`
  (46 uses across `rci-model`/`rci-runtime`).
- *V2 has no external users:* `Cargo.toml:20` is `2.0.0`, `CHANGELOG.md:3` says
  `## 2.0.0 — Unreleased`, and `git tag` is empty. So "preserving V2 behaviour"
  means preserving this workspace's own tests, which is a mechanical update -
  exactly what `98aeb21` already did to four matches.

**Verdict:** 3.0.0 can preserve V2 *behaviour* while breaking V2 *source shape*.
Those are different promises; the release notes must state only the first.

### Q6. Are there other hidden public API breaks?

**Yes - several, and they are the real risk.**

`#[non_exhaustive]` count across the workspace: **0 of 66 public enums.**

Growth-prone enums that A1/A3 will each force open:

| Enum | Location | Why it grows |
|---|---|---|
| `TokenizerProfile` | `rci-model/src/compatibility.rs:89` | A1 adds Mistral modes |
| `QuantFormat` | `rci-quant/src/lib.rs:12` | A3 adds Q4_K/Q6_K |
| `ArchitectureId` | `rci-model/src/compatibility.rs:6` | any new arch incl. Qwen3 |
| `MatrixFormat` | `rci-model/src/compatibility.rs:72` | tracks supported quant formats |
| `QuantizationFormat` | `rci-tensor/src/metadata.rs:4` | mirror of QuantFormat |
| `DType` | `rci-tensor/src/metadata.rs:19` | wraps `QuantizationFormat` |
| `DecoderWeight` | `rci-runtime/src/decoder.rs:127` | new weight kinds |

`docs/API_POLICY.md:43` explicitly classifies "variants to exhaustive enums" as
breaking and says "Do not classify those as harmless additions." The paraphrase
"new required enum variants" attributed to it at `docs/V3.md:343` is not in the
policy text.

**Second, unlisted break:** `QuantizationFormat` is a *narrower mirror*
(`Q4_0`, `Q8_0` only, `crates/rci-tensor/src/metadata.rs:4-7`) of `QuantFormat`.
It has **one** use (`crates/rci-tensor/tests/contracts.rs`) and its companion
`QuantizedBlockMetadata` is self-described as a placeholder that can construct
neither `TensorMetadata` nor a storage view (`:9-10`). So A3 creates a
consistency question: either widen the mirror too, or document that `rci-tensor`
deliberately lags. Recommended: **document the lag**, since the type is inert.
