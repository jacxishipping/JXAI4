# V3 architecture audit

Evidence-first technical audit of the unresolved V3 architecture decisions.
Read-only: no production code, reference pin, or qualification behavior was
changed. Every significant claim cites `path:line` or is marked **UNVERIFIED**.

Host: vultr, Linux 7.3.0-11-generic x86_64. Date: 2026-12-08.

Deliverables: `TOKENIZER_COMPARISON.md`, `CHAT_TEMPLATE_AUDIT.md`,
`MODEL_ASSET_COMPATIBILITY.md`, `NUMERICAL_QUALIFICATION_REPORT.md`,
`SERVING_ARCHITECTURE.md`, `V3_DECISION_MATRIX.md`, `API_COMPATIBILITY_REPORT.md`,
`HARDWARE_SUPPORT_MATRIX.md`, and `audit/` (reference pins, dependency audit,
quantization, MoE, V2→V3 migration, tokenizer scripts and raw results).
Machine-readable: `experiments/results.json`, `experiments/tokenizer_results.json`.

---

## Executive summary

### The one finding that changes a decision

**llama.cpp and HF `tokenizers` genuinely disagree on Mistral text** - 20 of 84
texts (76.19% agreement) - and the mechanism is now identified rather than
guessed: the GGUF's `tokenizer.ggml.scores` are **all zero** (32005/32005), and
llama.cpp's SPM path **ignores `tokenizer.json` merges** (215/215 adjacent output
pairs have no merge entry). HF honors the 58,980 merge ranks. Both segmentations
concatenate to the same characters in 83/84 texts, so this is a *tokenization
choice*, not corruption. All four disagreements quoted in `docs/W2_RESEARCH.md:288-291`
reproduce exactly - the corpus is not retained, so the rest is a documented
reconstruction, and I say so in the results file.

Consequence: the reference must be an explicit mode, not an implicit default.

### What is solid

- **F16 is a real API break, and bigger than documented.** Four exhaustive
  `QuantFormat` matches broke at `98aeb21^`, not three - three fixtures plus
  **production** `crates/rci-kernels/src/quantized.rs:167`. `QuantFormat` has no
  `#[non_exhaustive]` (`crates/rci-quant/src/lib.rs:9-17`).
- **The policy quote is a paraphrase.** `docs/API_POLICY.md:43` says "variants to
  exhaustive enums"; "new required enum variants" / "usually a major release"
  appear nowhere in that file, yet `docs/V3.md:343` attributes them to it.
- **No GPU backend exists.** Zero code, tests, or measurements for CUDA, ROCm,
  Metal, Intel, Vulkan; `Cargo.lock` has no GPU dependency. ADR-010 says GPU is
  out of scope (`DECISIONS_AND_RISKS.md:16`). Only AVX2 and NEON kernels exist;
  AVX-512/SVE are *detected* (`crates/rci-hardware/src/features.rs:31,51`) but no
  kernel uses them.
- **No serving code exists.** The ingredients do: `BatchQueue`
  (`crates/rci-runtime/src/batching.rs:71`), cancellation
  (`crates/rci-runtime/src/cancellation.rs`), bounded compute contexts
  (`crates/rci-scheduler/src/lib.rs:14-90`).
- **No MoE code exists**, and `llama.expert_count` is *rejected* at preflight
  (`crates/rci-runtime/tests/llama_loader.rs:102,111`) - correct strict behavior.

### What is blocked

- **Gemma 3 chat template**: the gated asset returns 401, the pinned llama.cpp
  templates tree has no Gemma 3 file, the local GGUF carries no template. Refuse
  with an explicit error; do not approximate.
- **K-quant loader integration**: scalar decoders exist
  (`crates/rci-quant/src/kquant.rs:42-44`) but are not wired into the loader;
  three local Q4_K_M checkpoints still do not load.
- **MoE real-checkpoint qualification** and **V2 hardware gates**: no assets,
  no hosts.

### Recommended sequence

1. Resolve D3 (F16 version rule) and record it.
2. W2 Mistral text profile: explicit tokenizer mode + fixtures.
3. K-quant loader integration with reference fixtures.
4. Re-evaluate MoE, serving, and GPU breadth only after assets and hosts exist.

---

## Decisions now ready for the owner

| # | Decision | Recommendation | Confidence |
|---|---|---|---|
| D1 | Mistral tokenizer reference | Both behaviors as explicit modes, defaulting to asset origin | 80% |
| D2 | `V3.md:150` label | Relabel as BPE with SPM-style pre-tokenization | 95% |
| D3 | F16 release rule | `3.0.0` with `#[non_exhaustive]` in the same release | 75% |
| D4 | Hardware P0 | CPU only (x86-64 + AArch64) | 90% |
| D5 | V2 supersession | Gradual, with an explicit owner record; no tag rush | 80% |
| D6 | Serving | SDK-only for V3.0; separate `rci-serve` crate if reopened | 75% |
| D7 | MoE | Phased, non-gating | 80% |
| D8 | Quant breadth | Q4_K/Q6_K through the loader; defer IQ/FP8/INT8/INT4 | 85% |
| D9 | Model assets | GGUF only for V3.0 | 85% |
| D10 | Gemma 3 template | Refuse with an explicit error until the asset exists | 90% |
| D11 | Pin update policy | Versioned registry + mandatory re-qualification | 90% |
| D12 | Numerical tolerance | Bit-exact where deterministic; documented per-surface otherwise | 90% |

Full options, risks, and reversibility: `V3_DECISION_MATRIX.md`.

---

## Section 1 - Repository and implementation audit

See `audit/REFERENCE_PIN_AUDIT.md` (reference pins and dependency provenance)
and `audit/DEPENDENCY_AUDIT_V3.md`. The verified pin facts:

| What | Value | Where |
|---|---|---|
| Pinned llama.cpp revision | `59b716523f1ba73be12a9f0f51eb4c072b7fa523` | `scripts/qualify_llama.py:18` |
| Installed llama.cpp binary | `1.1.0-dev (build 1, commit 59b7165)` | LM Studio 2.86.0 backend |
| `REFERENCE_REVISION` history | Never changed since introduction in `89ecc3a` | `git log -L` |
| HF stack | `tokenizers 0.22.2`, `transformers 4.57.3`, `torch 2.9.1+cpu`, `Jinja2 3.1.6` | `target/qualification-env` |

The pin is a hard gate: `qualify_llama.py`, `compare_prefill.py`, and
`generate_qwen_fixtures.py` all compare against it, and every report embeds it.
That is why D11 (pin update policy) matters more than it looks.

### Verified repo state

- `git tag` is empty: nothing has ever been released, so V2 has no users to migrate.
- `crates/rci-model/src/compatibility.rs:7-10` supports exactly `Llama`, `Qwen2`,
  `MistralSwa`, `Gemma3` - all dense.
- `docs/V3.md:47` states Mistral and Gemma accept token IDs only, and `:150`
  labels both "SentencePiece". The Mistral label is the one D2 addresses: the
  behavior is SPM-style with `▁`, but the algorithm is BPE over merge ranks.

---

## Section 5 - Quantization

See `audit/QUANTIZATION_SUPPORT.md`. The verified core:

`QuantFormat` (`crates/rci-quant/src/lib.rs:9-17`) is `Q4_0`, `Q8_0`, `F16`,
`BF16` - with no `#[non_exhaustive]`. Scalar K-quant decoders exist
(`crates/rci-quant/src/kquant.rs:42-44`, `decode_q4_k`/`decode_q6_k`) but are
integrated nowhere: a repo-wide grep finds no caller outside `kquant.rs` itself,
and the loader's accepted tensor types are only `Q4_0`/`Q8_0`
(`crates/rci-gguf/src/lib.rs:128-140`). That is why three local Q4_K_M
checkpoints still fail to load - a concrete, fixable blocker, not an unknown.

---

## Section 6 - Hardware

See `HARDWARE_SUPPORT_MATRIX.md`. ADR-010 puts GPU out of scope
(`DECISIONS_AND_RISKS.md:16`); `Cargo.lock` has zero GPU dependencies; the only
SIMD kernels are `simd/x86_64.rs` and `simd/aarch64.rs` (AVX2, NEON). AVX-512F
and SVE are detected (`crates/rci-hardware/src/features.rs:31,51`) but no kernel
uses them, so claiming them would be fabricated.

---

## Section 7 - API compatibility

See `API_COMPATIBILITY_REPORT.md`. Independently re-verified here:
`crates/rci-quant/src/lib.rs:9-17` has no `#[non_exhaustive]`, and at `98aeb21^`
four exhaustive matches existed - three fixtures plus production
`crates/rci-kernels/src/quantized.rs:167`. `docs/API_POLICY.md:43` says
"variants to exhaustive enums", not the "new required enum variants" phrasing
attributed to it at `docs/V3.md:343`.

---

## Section 8 - Serving

See `SERVING_ARCHITECTURE.md`. No HTTP server exists; `BatchQueue`
(`crates/rci-runtime/src/batching.rs:71`), cancellation
(`crates/rci-runtime/src/cancellation.rs`), and bounded compute contexts
(`crates/rci-scheduler/src/lib.rs:14-90`) are the seam a separate `rci-serve`
crate should use. W1 sampling and W5 fused batching are prerequisites.

---

## Section 9 - Mixture of Experts

See `audit/MOE_INVESTIGATION.md`. No MoE code exists; `llama.expert_count` is
rejected at preflight (`crates/rci-runtime/tests/llama_loader.rs:102,111`), which
is the correct strict behavior and should be kept. MoE is phased and
non-gating for V3.0.

---

## Section 12 - Model assets

See `MODEL_ASSET_COMPATIBILITY.md` and `CHAT_TEMPLATE_AUDIT.md`. Only GGUF is
implemented. Gemma 3's chat template cannot be obtained here (gated asset 401;
no file in the pinned llama.cpp templates tree; absent from the local GGUF), so
the correct output is an explicit refusal, never an approximation.

---

## Section 13 - Numerical qualification

See `NUMERICAL_QUALIFICATION_REPORT.md`. Existing tolerances are per-surface
and documented (Mistral logits 2e-5 absolute, `docs/MISTRAL_GGUF.md:156`; F16
conversion bit-exact 65,536/65,536, `docs/F16_QUALIFICATION.md:75`). Any tolerance
without a written justification is a defect, not a detail.

---

## Section 14 - Decision matrix

`V3_DECISION_MATRIX.md` holds D1-D12 with options, evidence, advantages,
disadvantages, compatibility, risks, effort, recommendation, confidence, and
reversibility. Its own split of urgent vs can-wait work:

- **Urgent** (blocks other work): the F16 version rule, the tokenizer reference
  and label, the pin policy, the tolerance policy.
- **Can wait**: serving, MoE, and any hardware expansion beyond CPU.

---

## Section 15 - Owner questions, answered from evidence

`docs/V3.md:363-376` asks six. What this audit can say without new authority:

1. **Hardware.** No GPU hosts exist, and no GPU code exists to run on them. Scope
   V3's performance goals to descriptive same-host tracking, or leave the
   performance gates `not_run` with reasons. Claiming G5-G8 without hosts would
   violate the project's own rule that merged code is not acceptance.
2. **V2 supersession.** V2 is unreleased (no tags, no users), and five of eleven
   gates are blocked on external resources, not code. A gradual V3 release with
   an explicit owner record is defensible; rushing a tag is not.
3. **Serving.** Stay SDK-only for V3.0. Reopen ADR-005 only once W1 sampling and
   W5 fused batching exist, and then as a separate `rci-serve` crate.
4. **MoE priority.** Keep it, but phased and non-gating. It is the largest risk,
   depends on W3, and cannot be qualified here without an MoE checkpoint.
5. **Quant breadth.** Q4_K/Q6_K is the right minimum - the decoders already
   exist and merely need loader integration. IQ/FP8/INT8/INT4 are not justified
   without models that need them.
6. **Model assets.** GGUF only for V3.0. The frozen corpus is genuinely missing
   and blocks any model-dependent gate until the owner supplies it.

---

## Risks, ranked

| Risk | Evidence | Mitigation |
|---|---|---|
| Silent tokenizer mode selection changes token IDs | 20/84 texts disagree between references | Make the mode explicit in config and in every report (D1) |
| A tolerance hides a real regression | 2e-5 is already in use for Mistral logits | Justify every tolerance; keep bit-exact where deterministic (D12) |
| An API break ships unnoticed | Four exhaustive matches, one production | Take the major bump and add `#[non_exhaustive]` in the same release (D3) |
| MoE memory claims exceed real capacity | No MoE code, no checkpoint | Keep it non-gating; require a real checkpoint for any claim (D7) |
| Reference pin drifts and old reports are reused | Every report embeds the pin | Versioned pin registry; a bump requires re-qualification (D11) |
| Hardware claims outrun tests | AVX-512/SVE detected but unused | Only claim a backend with code, tests, and measurements (D4) |

---

## Methodology and limits

- Every delegated result was re-verified by me against the source: the four
  `QuantFormat` match sites, the `API_POLICY.md` wording, ADR-010, the zero GPU
  dependencies, the unused K-quant decoders, and the absence of AVX-512/SVE
  kernels.
- The tokenizer differential was run here against the pinned llama.cpp binary
  and `tokenizers 0.22.2`. The original W2 corpus is not retained; four quoted
  strings reproduce exactly and the rest is a documented reconstruction.
- Read-only: no cargo build, no production code change, no reference-pin change.
  Any numerical or performance claim needing a release build is marked
  **UNVERIFIED** rather than asserted.
- Missing external assets (gated Gemma 3 template, MoE checkpoint, frozen
  corpus) are recorded as blockers, not as implementation failures.
