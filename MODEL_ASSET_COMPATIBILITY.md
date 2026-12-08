# Model asset compatibility

Scope: audit section 11. Read-only inspection of this host, 2026-12-08.

## What the repository can actually load

| Asset | Supported | Evidence |
|---|---|---|
| `model.gguf` (single file) | **Yes** - metadata + tensor directory | `crates/rci-gguf/src/lib.rs:169` (`GgufInfo::read`) |
| GGUF metadata values | **Yes** | `crates/rci-gguf/src/lib.rs:88` (`MetadataValue`) |
| GGUF tensor types | **F32, F16, BF16, Q4_0, Q8_0, I8, I16, I32, I64, F64** | `crates/rci-gguf/src/lib.rs:108-118` |
| `model.safetensors` | **No** | No safetensors reader in `crates/rci-gguf/` or `crates/rci-model/` (grep returned nothing) |
| Sharded safetensors | **No** | same |
| `config.json` | **Only as data** - no HF config schema interpreter | `target/qualification-models/tinymistral/config.json` is consumed by Python qualification scripts, not by Rust |
| `tokenizer.json` | **No Rust reader** | HF `tokenizers` reads it in Python only (`scripts/mistral_reference.py:36`) |
| `tokenizer_config.json` | **No** | Not present on disk for either model |
| `special_tokens_map.json` | **No** | Not present on disk |
| `generation_config.json` | **No** | Not present on disk |
| Chat templates | **Stored only, never rendered** | `crates/rci-runtime/src/qwen2_tokenizer.rs:22,131-134`; see `CHAT_TEMPLATE_AUDIT.md` |
| Remote model repositories | **No** - automatic download is a non-goal | `docs/V3.md` non-goals ("Automatic model download") |
| Local model directories | **GGUF file paths only** | Loaders take explicit paths |

`GgufInfo` is documented as an *inspection snapshot, not a model execution object*
(`crates/rci-gguf/src/lib.rs:157`). Architecture acceptance happens in the runtime
loaders, not here.

## Local assets actually present

`target/qualification-models/`:

| Path | Size | Role |
|---|---|---|
| `tinymistral/tinymistral-248m.q8_0.gguf` | 265,261,344 B | Mistral Q8_0 reference model |
| `tinymistral/tinymistral-248m.expanded-f32.gguf` | 993,756,832 B | F32-expanded oracle input |
| `tinymistral/tokenizer.json` | 1,796,355 B | 32,000 vocab, 58,980 merges |
| `tinymistral/config.json` | 562 B | HF config for the Python oracle |
| `tinymistral/transformers-reference.json` | 6,526,076 B | Retained oracle output |
| `gemma-3-270m-Q8_0.gguf` | - | Gemma 3 text model, 33 KV, no `chat_template` |

No `safetensors`, no `tokenizer_config.json`, no shard index for either model.

## HF compatibility vs GGUF compatibility are different problems

- **GGUF**: this project's actual path. Supported for inspection and for the four
  qualified dense families.
- **HF (safetensors + JSON sidecars)**: not supported at all in Rust. The Python
  qualification environment uses the HF stack as an *oracle*, not as a loader
  this library implements.

Conflating them would be the mistake the audit warns about: passing HF's
`transformers` oracle tests proves nothing about this library's GGUF loader, and
vice versa.

## Minimum asset support for V3.0

Proposed, evidence-based:

**Required (already achievable):**
1. Single-file GGUF with strict validation - exists.
2. `tokenizer.ggml.*` metadata consumed by a Rust tokenizer - partially; Mistral
   and Gemma are token-ID only today (`docs/V3.md` starting-point table).
3. Explicit local paths; no downloads - exists.

**Not required for V3.0 (and should stay out):**
4. safetensors loading - a different ecosystem; HF parity is not a stated goal.
5. Sharded GGUF - no model in scope needs it.
6. `generation_config.json` / `special_tokens_map.json` - GGUF carries these as
   metadata keys already.
7. Remote repositories - an explicit non-goal.

## Integrity and revision pinning

The GGUF parser enforces structural limits (`ParseLimits`, `crates/rci-gguf/src/lib.rs:14`)
and rejects malformed files (`GgufError`, `:42`). Model *identity* pinning is done
by SHA-256 in qualification scripts, e.g. `MODEL_SHA256` at
`scripts/qualify_llama.py:17` and the per-input digest checks in
`scripts/mistral_reference.py:33`.

That split is correct and should be preserved: the parser validates structure, the
qualification layer validates identity.
