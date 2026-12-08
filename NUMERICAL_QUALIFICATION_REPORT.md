# Numerical qualification report

Scope: audit section 4. This report separates **numerical correctness** from
**tokenizer correctness** deliberately; the tokenizer fork is in
`TOKENIZER_COMPARISON.md` and is not a numerical issue.

## 1. The oracle, verified from retained artifacts

Read from `target/qualification-models/tinymistral/transformers-reference.json`
(not from memory):

| Field | Recorded value |
|---|---|
| reference | `Transformers MistralForCausalLM eager CPU, full-sequence use_cache=false` |
| `torch_version` | `2.9.1+cpu` |
| `transformers_version` | `4.57.3` |
| `Jinja2` | `3.1.6` |
| `numpy` | `2.5.5` |
| `python` | `3.14.8` |
| `attention_implementation` | `eager` |
| `threads` / `interop_threads` | 1 / 1 |
| `deterministic_algorithms` | `True` |
| `use_cache` | `False` |
| `stop_token` | 32001 |
| records | 5, each with `prompt`, `generated_ids`, `logits` (32005), `full_causal_logits` (32005) |

The report also pins `reference_files_sha256` for 8 files, including
`modeling_mistral.py`, `modeling_rope_utils.py`, `masking_utils.py`,
`cache_utils.py`, `libtorch_cpu.so` and `libtorch_python.so`. That is the right
pattern: the oracle's *own source* is hashed, not just its version string.

Installed stack confirmed live in `target/qualification-env`:
`tokenizers 0.22.2`, `transformers 4.57.3`, `torch 2.9.1+cpu`, `jinja2 3.1.6`.

## 2. What is actually verified vs asserted

**Verified:**
- Versions and settings above, from the retained JSON.
- Determinism settings are explicitly recorded (`deterministic_algorithms`,
  1 thread, `use_cache=False`).
- Tolerances are already documented per surface, e.g. **2e-5 absolute** with
  stable f64 normalization for Mistral logits (`docs/MISTRAL_GGUF.md:156`).
- F16 conversion is qualified **bit-exactly** against the pinned ggml table:
  all 65,536 encodings identical (`docs/F16_QUALIFICATION.md:75`), including the
  signaling-vs-quiet NaN distinction (`:44-61`).

**Not verified by this audit:**
- Attention implementation differences beyond `eager` (no SDPA/flash comparison
  was run here).
- RoPE behavior across `modeling_rope_utils.py` variants.
- KV cache numerics (the oracle uses `use_cache=False`; the runtime does use a
  cache, so this is a genuine gap in the comparison method, not a bug).
- Long-context behavior.
- FP16/BF16 activation numerics in the runtime (only F16 *storage conversion* is
  qualified).

Anything not listed under "Verified" is **UNVERIFIED** and should not be claimed.

## 3. Where numerical differences can originate - keep these separate

| Source | How to tell it apart |
|---|---|
| Model implementation | same oracle, different Rust op -> logits diverge on all prompts |
| Precision | same op, different dtype -> divergence scales with magnitude |
| Hardware | same binary, different host -> compare per-host |
| Kernel selection | reported in `SelectionReport`; compare with dispatch forced to baseline |
| Model assets | weight/manifest SHA-256 mismatch (`model_sha256`, `manifest_sha256` are pinned) |
| **Tokenizer** | different *token IDs* - check ids first; if ids differ, logits are not comparable at all |

That last row is the one this audit most wants to prevent: with the Mistral
tokenizer fork unresolved, a logit comparison between HF-driven and
llama.cpp-driven runs is meaningless. **Compare token IDs before logits.**

## 4. Recommended tolerances and regression tests

Grounded in what is already documented, not invented:

| Surface | Recommendation | Basis |
|---|---|---|
| Mistral F32 logits vs Transformers | keep **2e-5 absolute** | already documented, `docs/MISTRAL_GGUF.md:156` |
| F16 storage conversion | **bit-exact**, 65,536/65,536 | already qualified, `docs/F16_QUALIFICATION.md:75` |
| Quantized block decode | bit-exact vs reference fixtures | project rule: no tolerances where the reference is deterministic |
| BF16 retained matrices | bit-exact vs expansion | `docs/BF16_QUALIFICATION.md` |
| Gemma 3 GELU | **labelled comparison only** - FP32 tanh-GELU oracle vs llama.cpp FP16 table are different arithmetic | `scripts/qualify_gemma3.py:2-6` |
| Prefill vs decode | bit-identical is the target; any tolerance must be justified in the report | `docs/V3.md` W5 exit criteria |
| Sampling | seeded bit-reproducibility across targets, plus a pre-registered frequency bound | `docs/V3.md` W1 |

**Rule to preserve:** a tolerance may only be introduced where the reference is
inherently non-deterministic or uses different arithmetic, and the justification
must be written down. Softmax in f64 for normalization is the established
pattern (`docs/MISTRAL_GGUF.md:156`).

## 5. Specific risks for V3

1. **KV cache is unqualified against the oracle.** The retained oracle runs
   `use_cache=false`, so cache-on vs cache-off equivalence is not covered by
   these reports. It should be an explicit V3 test.
2. **Gemma 3 has no identical-arithmetic reference.** Its GELU differs between
   oracle and llama.cpp, so only Transformers can be the oracle; llama.cpp
   numbers must stay labelled descriptive.
3. **Quantized-activation path** (`docs/V3.md` W3) is opt-in and must never be
   silently selected, or numerical regressions become unattributable.
4. **Do not compare cross-tokenizer logits.** See section 3.

## 6. What this audit did not do

No inference was run against the Rust implementation in this investigation (it
would have required builds and changed nothing about the decisions). The
recommendations above rest on retained artifacts and documented pins, and are
therefore strongest on "what is pinned" and weakest on "what the numbers
currently are".
