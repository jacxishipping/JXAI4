# Chat template audit

Scope: `docs/V3.md:155-156` (chat orchestration deliverable), `:162-163` (golden-test
exit criteria), W2 D3. Every claim below was executed on this host, 2026-12-08.

## What the repository can do today

| Capability | State | Evidence |
|---|---|---|
| Store a template | **Yes, as an opaque string** | `crates/rci-runtime/src/qwen2_tokenizer.rs:22` (`pub chat_template: Option<String>`) |
| Read `tokenizer.chat_template` from GGUF | **Yes** | `crates/rci-runtime/src/qwen2_tokenizer.rs:131-134` |
| Reject a non-string template | **Yes** | `crates/rci-runtime/src/qwen2_tokenizer.rs:134` (`return Err(bad(...))`); test `crates/rci-runtime/tests/qwen_tokenizer_loader.rs:194` |
| Preserve template text verbatim | **Yes** | `crates/rci-runtime/tests/qwen_tokenizer_loader.rs:149` (`Some("{{ inert text }}")`) |
| **Render** a template | **No** | No Jinja engine anywhere in `crates/`; the string is never evaluated |
| Per-family templates | **No** | Only the generic Qwen2 loader path reads the key |
| Tool-call / multimodal markers | **No** | Not implemented |

So "chat template execution is explicitly outside the documented tokenizer
interface" (`docs/V3.md`, W2 gap) is accurate: the repo carries the template as
data and deliberately does not interpret it.

## Local model assets: no template is present

| Asset | `chat_template` key |
|---|---|
| `target/qualification-models/gemma-3-270m-Q8_0.gguf` | **absent** (0 occurrences) |
| `target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf` | **absent** (0 occurrences) |

Only `target/qualification-models/tinymistral/config.json` exists on disk; there is
no `tokenizer_config.json`, `special_tokens_map.json` or `generation_config.json`
for either model. Nothing local can supply an authoritative template.

## Why llama.cpp `/apply-template` cannot be the reference

Executed against the pinned `llama-server` (commit `59b7165`) with the TinyMistral
GGUF and `messages=[{system:"SYS"},{user:"hi"}]`:

```
{"prompt":"<|im_start|>system\nSYS<|im_end|>\n<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"}
```

That is **ChatML** (`<|im_start|>`/`<|im_end|>`), which is not Mistral's format and
not anything this model defines. llama.cpp falls back to a hardcoded default when
the GGUF carries no `chat_template`, so its output reflects its own fallback, not
the model. It is therefore not evidence about any family's template. The same
fallback explains the Gemma 3 ChatML result recorded in `docs/W2_RESEARCH.md:573`.

## The exact external dependency blocking Gemma 3

The deliverable is golden tests of Gemma 3's template. A golden test needs the
authoritative template text. Blockers, each independently verified or documented:

1. **HF checkpoint is access-restricted.** `google/gemma-3-270m-it` returns 401.
   Recorded in `docs/W2_RESEARCH.md:573`. The local GGUF has no template key
   (verified above), so the gated HF repo is the only canonical source.
2. **Pinned llama.cpp does not ship it.** `docs/W2_RESEARCH.md:573` records the
   `models/templates/` tree as 86 entries with no Gemma 3 file
   (`google-gemma-3-27b-it.jinja` 404).
3. **llama.cpp cannot substitute.** Proven above: it emits ChatML.

So the blocker is **an access-controlled external asset** (Gemma 3's
`tokenizer_config.json` / `chat_template`), not missing implementation effort.
Rule 8 applies: this is not an implementation failure. Any template written from
memory of Gemma 2 would be an approximation, which the operating rules forbid.

## Mistral: obtainable, but with a provenance caveat

TinyMistral is a **base** model: its `config.json` and GGUF carry no template. The
only publicly obtainable Mistral-family template is `Mistral-7B-Instruct-v0.3`'s,
which belongs to a *different* model. A golden test using it must be labelled as
pinning foreign template text, or it is a false claim about TinyMistral.

## What is implementable without any external asset

The Jinja subset and renderer are implementable and testable against the pinned
`Jinja2 3.1.6` in `target/qualification-env`. What cannot be closed locally is the
*authoritative template text* per family. That split is the honest boundary:

- **Implementable now:** renderer, message model (system/user/assistant),
  tool-call markers as data, generation-prompt assembly, error path for unknown
  templates.
- **Blocked now:** Gemma 3 golden test (needs the gated asset).
- **Feasible with a caveat:** Mistral golden test against a labelled foreign
  template.

## Recommended refusal path

For any family whose template is unknown, the API must return an explicit error
naming the missing asset, never a default template. This matters because llama.cpp's
own behaviour here is exactly the silent-default failure mode to avoid: it answers
with ChatML and looks successful.
