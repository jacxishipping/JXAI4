# Mixture of Experts

Scope: audit section 9. Read from source, 2026-12-08.

## 1. What MoE functionality already exists

**None.** The only occurrences of "expert" are rejection paths and a documented
non-support statement:

| Location | What it says |
|---|---|
| `crates/rci-runtime/src/mistral.rs:14-16` | "No eviction, **mixture of experts**, hybrid windows, scaled RoPE or fused QKV." |
| `crates/rci-runtime/tests/llama_loader.rs:111` | `("llama.expert_count", gguf::Meta::Number(8))` appears inside `invalid_metadata_rejects_before_any_payload_read` (`:102`), asserting `load_llama_f32(...).is_err()` (`:91-99`) |

So an MoE metadata key is actively **rejected at preflight, before any payload
read** - the correct strict-loader behavior, and the opposite of name-based
acceptance.

No expert routing, no top-k gating, no expert weight residency, no expert
parallelism. The four supported architectures are `Llama`, `Qwen2`,
`MistralSwa`, `Gemma3` (`crates/rci-model/src/compatibility.rs:7-10`), all dense.

## 2. What is missing

Everything except the rejection path:

- Expert routing and top-k selection.
- Per-expert weight residency and a memory plan that accounts for **all**
  experts, not just the activated ones.
- Quantized expert weights (depends on W3).
- Expert placement / offloading (depends on hardware work that does not exist).
- Routing verification in tests - routing decisions must be checked, not just
  final logits (`docs/V3.md` W4 exit criteria).

## 3. Can dense and MoE share the same core interfaces?

**Partially, and the boundary should be explicit.** From the code:

- **Shareable:** the GGUF parser (`crates/rci-gguf`), tensor/quant decoding
  (`crates/rci-quant`), attention and KV cache (`crates/rci-attention`), the
  compute context (`crates/rci-scheduler`).
- **Not shareable as-is:** the FFN block. Dense models have one SwiGLU/GeGLU
  feed-forward; MoE replaces it with a gate + N experts + combine. That is a new
  trait or enum variant in `rci-model`, not a flag on the dense path.

So: shared foundation, distinct FFN module. Pretending MoE is "dense with a
switch" would be the name-based compatibility the loader rules forbid.

## 4. Should MoE be mandatory for V3.0?

**No.** Evidence:

1. It is the largest new code surface and the highest risk (`docs/V3.md` R-V3-5,
   "MoE memory claims exceed real capacity").
2. It depends on W3 for the likely quantized formats, which is itself not
   integrated into the loader yet.
3. There is **no MoE checkpoint** on this host, and no frozen-corpus manifest -
   the same external-asset blocker as V2. A MoE deliverable cannot be qualified
   here, so claiming it in V3.0 would violate the project's own rule that no
   milestone is accepted on merged code alone.
4. Dense breadth (W2 text/chat) delivers more user value per unit of risk.

## 5. What should be deferred

- All of it, out of V3.0's *required* gates, into a phased W4 that is allowed to
  be `not_run` with a reason.
- Multi-GPU expert parallelism: no GPU support exists at all.
- Expert offloading: depends on NUMA placement work that is unverified.

## 6. Phased recommendation

| Phase | Deliverable | Gate |
|---|---|---|
| 0 (now) | Keep strict rejection; add a test that an MoE GGUF fails with an actionable message | must pass |
| 1 | Expert FFN module with a synthetic tiny MoE (2-4 experts) and routing assertions | scalar reference, deterministic routing |
| 2 | One exact real MoE checkpoint vs FP32 reference, routing checked | requires external asset |
| 3 | Quantized experts | requires W3 loader integration |
| 4 | Expert placement / offloading | requires hardware + NUMA work |

Phases 0-1 are achievable locally. Phases 2+ are blocked on assets, exactly like
V2's checkpoint gates.

## 7. Relevant models

Mixtral and DeepSeek-MoE variants are the obvious targets, but **none is
available locally**, so any statement about their file layouts here would be
UNVERIFIED. The plan should not name a specific architecture as "supported"
until an exact identity is loaded and qualified.
