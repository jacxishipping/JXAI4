# W2 Research Brief - Text and chat coverage

Scope: evidence-backed implementation brief for `docs/V3.md:144` (`### W2 - Text and
chat coverage`), deliverables at `docs/V3.md:150-157`, exit criteria at
`docs/V3.md:159-164`. This brief is research only. It changes no source file and
does not re-qualify any support-matrix row.

## 0. Method, provenance, and two corrections to the task premise

Two premises supplied with the assignment are **false on this host**, and one of
them changes the answer to question 2. Both are corrected here rather than
inherited.

1. **"No llama.cpp binary" is false.** A llama.cpp build exists at
   `/root/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-avx2-2.86.0/`.
   Its `llama-server --version` reports `version: 1.1.0-dev (build 1, commit
   59b7165)`, which is the pinned `REFERENCE_REVISION` at
   `scripts/qualify_llama.py:18` (`59b716523f1ba73be12a9f0f51eb4c072b7fa523`),
   truncated to seven characters. It is therefore a *revision-correct* reference.
   It is **not** a hash-correct reference: the committed reports record a
   different `llama-server`/library hash set (see section 2.3).
2. **"No Python tokenizers/transformers packages installed" is false.** The
   pinned environment `target/qualification-env/bin/python` carries
   `tokenizers 0.22.2`, `transformers 4.57.3`, `Jinja2 3.1.6`, `torch 2.9.1+cpu`
   on Python 3.14.8. No install is needed, which matters because PyPI egress is
   blocked here (`CONNECT tunnel failed, response 403`).

Verification method actually used. GGUF metadata was read with a purpose-written
parser (no third-party GGUF reader), key by key. Reference token IDs were captured
from the pinned revision through `llama-server`'s HTTP `/tokenize` endpoint with
`content`, `add_special`, `parse_special`, and `with_pieces`. A direct C-ABI
`ctypes` binding was attempted first and abandoned: the probe segfaulted inside
`llama_model_load_from_file` because of a `llama_model_params` layout mismatch, so
that path is not used and none of its output is relied on.

Evidence classes are kept separate throughout:

- **Read** - a file or metadata key quoted here, or a reference response captured
  verbatim in this session.
- **Reproduced** - a differential run whose case counts are stated.
- **Not established** - stated as such, never filled with a plausible inference.

## 1. What distinguishes Gemma's SPM from the already-qualified Llama SPM

### 1.1 Where the current code stops on each model

Running the existing, unmodified example binary on the real artifacts:

- `./target/debug/examples/llama-tokenize target/qualification-models/gemma-3-270m-Q8_0.gguf hello`
  returns `Error: Unsupported("tokenizer.ggml.add_sep_token")`.
- the same binary on `target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf hello`
  returns `Error: Unsupported("tokenizer.ggml.merges")`.

Both errors come from the metadata whitelist at
`crates/rci-runtime/src/llama_tokenizer.rs:124-143`: any key outside that list is
rejected via `SpmLoadError::Unsupported` (`:143`). `tokenizer.ggml.add_sep_token`
is genuinely absent from the list, and `tokenizer.ggml.merges` is not a key the SPM
loader consumes at all.

Neither rejection is a property of the models. Both are loader-policy choices, and
both are the *first* of a chain (section 1.4).

### 1.2 Gemma GGUF metadata actually read

`target/qualification-models/gemma-3-270m-Q8_0.gguf` carries 33 metadata keys:

`general.architecture` (= `gemma3`), `general.type`, `general.name`,
`general.basename`, `general.size_label`, `general.license`, `general.tags`,
`gemma3.context_length`, `gemma3.embedding_length`, `gemma3.block_count`,
`gemma3.feed_forward_length`, `gemma3.attention.head_count`,
`gemma3.attention.layer_norm_rms_epsilon`, `gemma3.attention.key_length`,
`gemma3.attention.value_length`, `gemma3.rope.freq_base`,
`gemma3.attention.sliding_window`, `gemma3.attention.head_count_kv`,
`tokenizer.ggml.model`, `tokenizer.ggml.pre`, `tokenizer.ggml.tokens`,
`tokenizer.ggml.scores`, `tokenizer.ggml.token_type`,
`tokenizer.ggml.bos_token_id`, `tokenizer.ggml.eos_token_id`,
`tokenizer.ggml.unknown_token_id`, `tokenizer.ggml.padding_token_id`,
`tokenizer.ggml.add_bos_token`, `tokenizer.ggml.add_sep_token`,
`tokenizer.ggml.add_eos_token`, `tokenizer.ggml.add_space_prefix`,
`general.quantization_version`, `general.file_type`.

Values that matter for tokenizer construction:

| key | value |
| --- | --- |
| `tokenizer.ggml.model` | `llama` |
| `tokenizer.ggml.pre` | `default` |
| `tokenizer.ggml.add_bos_token` | `True` |
| `tokenizer.ggml.add_sep_token` | `False` |
| `tokenizer.ggml.add_eos_token` | `False` |
| `tokenizer.ggml.add_space_prefix` | `False` |
| `tokenizer.ggml.bos_token_id` | `2` |
| `tokenizer.ggml.eos_token_id` | `1` |
| `tokenizer.ggml.unknown_token_id` | `3` |
| `tokenizer.ggml.padding_token_id` | `0` |

`tokenizer.ggml.model` = `llama` selects the SPM path in llama.cpp
(`src/llama-vocab.cpp`, the `tokenizer_model == "llama"` branch), not BPE. So
"Gemma 3 is SPM" is correct as a *code path* claim even though no `.model` file or
`tokenizer.json` is involved.

**There is no chat template in this file.** The key set above contains no
`tokenizer.chat_template` entry; the file has exactly 33 keys and none of them
match `chat` or `template` (checked explicitly). This is the load-bearing fact for
deliverable D3 and for question 3.

### 1.3 The four structural differences

**(a) `token_type` set: a fourth kind with no representation in the current enum.**
`crates/rci-tokenizer/src/spm.rs:10-15` defines exactly four kinds -
`Normal`, `Unknown`, `Control`, `Byte`. Gemma's `tokenizer.ggml.token_type` uses
value **4** (user-defined), which the loader's match at
`crates/rci-runtime/src/llama_tokenizer.rs:232-241` does not accept:

```
MetadataValue::I32(1) => SpmTokenKind::Normal,
MetadataValue::I32(2) => SpmTokenKind::Unknown,
MetadataValue::I32(3) => SpmTokenKind::Control,
MetadataValue::I32(6) => SpmTokenKind::Byte,
_ => return Err(SpmLoadError::Unsupported(
    "token type: expected normal/unknown/control/byte".into(),
)),
```

Gemma's histogram over all 262,144 tokens (read from metadata):

| type | count | id ranges |
| --- | --- | --- |
| 1 normal | 255,474 | `(494, 255967)` |
| 3 control | 6,249 | `(0,4)`, `(6,106)`, `(256001, 262143)` |
| 4 user-defined | 165 | `(5,5)`, `(107,237)`, `(255968, 256000)` |
| 6 byte | 256 | `(238, 493)` |
| 2 unknown | **0** | none |

The 165 type-4 entries are id 5 `[multimodal]`, ids 107-137 (newline runs up to 31
characters), ids 138-167 (space runs 2-31 characters), ids 168-237 (HTML tags such
as `<table>`, `<td>`, `</footer>`), and ids 255968-256000 (whitespace/control
characters such as `\t`).

**(b) No type-2 unknown token, yet `unknown_token_id` is 3.** Type is derived from
the `token_type` array, and id 3 is typed **3 (control)**, not 2. The existing
constructor rejects that inconsistency at `crates/rci-tokenizer/src/spm.rs:123-125`:

```
if unknown != specials.unknown {
    return Err(invalid("unknown ID must identify the unique unknown token"));
}
```

This is not cosmetic: with type 4 remapped to 1 but id 3 left as control, the
loader fails with `InvalidVocabulary("unknown ID must identify the unique unknown
token")` (reproduced). llama.cpp does not reject it; it instead overrides the
attribute at load and logs `control-looking token: 212 '</s>' was not
control-type; this is probably a bug in the model. its type will be overridden`
(verbatim from the local server log for this model). So the two implementations
disagree about whether this metadata is fatal.

**(c) Score structure is not plain `-(id - offset)`.** For the 255,474 normal
tokens, scores are strictly decreasing, but they deviate from `-(id-494)` on
exactly 19,225 ids - every one of them a uniform `-31.0` shift - over the
contiguous block `236743..255967`, plus one isolated outlier: id 1494 (`▁high`)
scores `-1000.0`. Byte tokens 238-493 all score `0.0`; type-3 and type-4 tokens
score `-1000.0`. Any fixture that assumes a clean linear score ladder will
mis-encode near the end of the vocabulary. This is why score values must be read
from the file, not reconstructed.

**(d) `add_space_prefix` is already supported, so it is not the blocker.**
`crates/rci-runtime/src/llama_tokenizer.rs:161` reads
`tokenizer.ggml.add_space_prefix` with default `true`, and
`crates/rci-tokenizer/src/spm.rs:355-357` applies the `▁` prefix conditionally. The
normalizer at `spm.rs:358-360` is a plain metaspace substitution
(`' '` -> `U+2581`) with no NFKC, no case folding and no XCDA table. Gemma declares
`add_space_prefix=False`, and that path already works. Reporting the normalizer as
the Gemma blocker would be wrong.

### 1.4 The real second blocker: user-defined pieces are literal merge atoms

Remapping type 4 to a known kind is necessary but **not sufficient**. Two
demonstrations, both reproduced on a rebuilt copy of the GGUF with only
`token_type` rewritten:

- With type 4 -> 1 and unknown-id 3 -> type 2, the *existing* qualified SPM code
  loads Gemma and encodes ordinary text correctly: `hello world` -> `[2, 23391,
  1902]`, matching the reference. So the score-based merge loop is right for Gemma.
- But on text that contains a type-4 piece, the same build diverges:
  `a  b` -> `[2, 236746, 236743, 518]` where the reference gives `a`, then `138`
  (`'  '`), then `b`; `x<table>y` -> `[2, 236781, 236820, 5127, 236813, 236762]`
  where the reference gives `x`, `168` (`<table>`), `y`.

Reference behaviour, captured verbatim from `/tokenize` with `with_pieces=true`:

| input | reference pieces |
| --- | --- |
| `a b` | `(236746,'a')`, `(518,' b')` |
| `a  b` | `(236746,'a')`, `(138,'  ')`, `(236763,'b')` |
| `a   b` | `(236746,'a')`, `(139,'   ')`, `(236763,'b')` |
| `<tbody>` | `(171,'<tbody>')` |
| `x<table>y` | `(236781,'x')`, `(168,'<table>')`, `(236762,'y')` |
| `a\tb` | `(236746,'a')`, `(255968,'\t')`, `(236763,'b')` |
| 33 spaces between `a` and `b` | `(236746,'a')`, `(167, 31 spaces)`, `(138,'  ')`, `(236763,'b')` |
| 40 spaces between `a` and `b` | `(236746,'a')`, `(167, 31 spaces)`, `(145, 9 spaces)`, `(236763,'b')` |

The pattern is a **greedy longest-prefix literal scan over the raw input**: 33
spaces split 31+2 and 40 split 31+9 because 31 is the longest single piece. The
mechanism is visible in the pinned reference source, fetched and read as
`ggml-org/llama.cpp@59b7165 src/llama-vocab.cpp`:

- user-defined pieces are inserted into a dedicated matcher alongside the normal
  trie: `if (vocab.is_normal(id) || vocab.is_user_defined(id) || vocab.is_unused(id))
  { token_matcher.insert(...); }` and `if (vocab.is_user_defined(id)) {
  user_defined_token_matcher.insert(...); }` (lines 1054-1062);
- `normalize_prefix` returns a user-defined match as the normalization result
  ahead of any XCDA normalization (lines 1304-1310);
- user-defined tokens are *still* pre-tokenized when `parse_special == false`
  (lines 3730-3736, whose comment states "User-defined tokens are still
  pre-tokenized before everything else");
- their scores are forced to `0.0` during candidate selection so they win
  (line 1155-1158), and they are copied literally when detokenized
  (lines 4212-4214).

Two consequences for the implementation.

1. There is no "remap 4 -> 1" shortcut. `lookup` indexes *all* tokens by piece
   (`crates/rci-tokenizer/src/spm.rs:145-163`, `:190-195`), so re-typing 4 -> 1
   loads the model but silently produces merged `▁`-collapsed output instead of
   literal atoms. A user-defined kind with its own pre-merge partition step, in the
   style already present for BPE at `crates/rci-tokenizer/src/qwen.rs:305-345`, is
   required.
2. `qwen.rs` is the right precedent, and notably it is *stricter* than llama.cpp
   in one respect: `encode_with_specials` documents that trait encoding uses
   `parse_special=false` but user-defined strings are still recognized, with
   control/unknown spellings left as ordinary text
   (`crates/rci-tokenizer/src/qwen.rs:305-310`), and its special list is sorted by
   descending piece length with an ascending-id tie-break (`:262-267`). llama.cpp
   sorts its special cache the same way by length only
   (`src/llama-vocab.cpp:3507-3511`).

**Not established:** the exact interaction between `▁` whitespace escaping and the
user-defined literal matcher inside `llama_vocab::impl::normalize`. The user-defined
trie matches raw input bytes while the SPM path also runs
`llama_escape_whitespace` (`src/llama-vocab.cpp:3867-3869`, applied at `:3929`), and
`▁▁` is not a vocabulary piece in this model, so the precise code path by which two
spaces reach id 138 is not pinned down here. The *observable* behaviour in the table
above is established; the internal mechanism is not, and should not be assumed when
implementing. Reimplementing the observed longest-prefix behaviour and testing it
against the captured vectors is the sound path.

### 1.5 Mistral is not a SentencePiece model in llama.cpp's path, despite V3

`docs/V3.md:150` describes "Text profiles for Mistral (SentencePiece) and Gemma
(SentencePiece)". For the artifact in this repo that label is misleading.

`target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf` has 22
metadata keys, including `tokenizer.ggml.merges` (58,980 entries) - a BPE key that
the SPM loader rejects outright. Its `tokenizer.ggml.token_type` histogram is
`{1: 31999, 3: 6}` with **no** type 2 and no type 6. The six control tokens are id
0 (`<unk>`) and ids 32000-32004 (`<|bos|>`, `<|endoftext|>`, `[PAD]`,
`<|ASSISTANT|>`, `<|USER|>`). It declares `bos=32000`, `eos=32001`,
`unk=0`, `padding=32002`.

The GGUF is named `llama` and has no `tokenizer.ggml.pre` key, so it lands on the
SPM path anyway. And empirically the SPM algorithm reproduces the reference
exactly. Rebuilding the GGUF with the `merges` key dropped, byte pieces marked type
6, id 0 marked type 2, and ids 1-2 marked normal, the existing
`SentencePieceBpe` gives:

| text | our tokens (minus BOS) | reference `/tokenize` |
| --- | --- | --- |
| `The quick brown fox` | `[415, 2936, 9060, 12459, 28744]` | `[415, 2936, 9060, 12459, 28744]` |
| `hello world` | `[6312, 28709, 1526]` | `[6312, 28709, 1526]` |
| `antidisestablishmentarianism` | `[6891, 2021, 9221, 1231, 12243, 9459, 1443]` | identical |

Differential over 44 non-NUL corpus texts: **44/44 match, 0 mismatches**. An
independent score-priority simulation written from scratch produced the same IDs,
so this is not an artefact of one implementation.

Read from `tokenizer.json` for the same model: normalizer is
`Sequence[Prepend("▁"), Replace(" " -> "▁")]`, `pre_tokenizer` is `null`, model is
`BPE` with `byte_fallback=true`, decoder is
`Sequence[Replace("▁"->" "), ByteFallback, Fuse, Strip(" ", start=1)]`, and the
post-processor inserts `<|bos|>`. Its `model.merges` array is byte-identical to the
GGUF's `tokenizer.ggml.merges`, and the vocabulary order matches for ids 0-31,999.

**The two references disagree on Mistral.** HF `tokenizers 0.22.2` driven from the
same `tokenizer.json` gives different IDs on 31 of 56 texts, because it applies
merge ranks and never merges `▁` into a static piece, while llama.cpp's score
greedy merge does:

| text | HF `tokenizers` | llama.cpp |
| --- | --- | --- |
| `The quick brown fox` | `[415, 2936, 9060, 285, 1142]` | `[415, 2936, 9060, 12459, 28744]` |
| `antidisestablishmentarianism` | `[2725, 313, 278, 374, 27753, 466, 9459, 1443]` | `[6891, 2021, 9221, 1231, 12243, 9459, 1443]` |
| `  hello  ` | `[259, 6312, 28709, 259]` | `[2287, 21558, 259]` |
| `▁high` | `[28705, 1486]` | `[259, 9301]` |

For Mistral, `rank('▁f','o') = 27131` and `rank('o','x') = 1702`, and no `▁fox`
merge exists, so HF cannot produce `▁fox` even though the reference does. This is a
genuine behavioural fork between the stated "SentencePiece" label and the
`tokenizers` reference, and it is a decision the implementation must document, not
paper over. W2's exit criterion is a differential against *pinned reference
drivers* (`docs/V3.md:150-152`, `:160-161`), and the existing pattern pins
llama.cpp, so llama.cpp is the consistent choice - but the label at
`docs/V3.md:150` should be corrected rather than carried into a report.

## 2. Can a differential reference be built without llama.cpp or HF transformers?

### 2.1 Direct answer

**Yes, both are available here, and neither needs to be installed.** The premise
question is therefore answered by removing the premise.

### 2.2 llama.cpp as reference: exact approach and trust basis

Approach actually used and validated in this brief:

1. Start the pinned build with the model: `llama-server -m <gguf> --port <p>`.
2. Capture IDs by POSTing to `/tokenize` with
   `{"content": <str>, "add_special": <bool>, "parse_special": <bool>, "with_pieces": <bool>}`.
3. Record, alongside every captured vector, the binary and library hashes and the
   reported build string, exactly as the existing generator does via
   `scripts/generate_spm_fixtures.py:11-22` (`sha`, `linked_libraries`) and
   `scripts/qualify_llama.py:36-46`.

Trust basis, stated honestly: the build is pinned to the correct *revision*
(`scripts/qualify_llama.py:18`, matched by the `b1-59b7165` build string) but the
binaries are **not** byte-identical to those behind the committed reports. Recorded
in this session:

- local `llama-server` sha256 `b3b8cda2953029658b8d2b0984ebb6730f4324f0895b28b88c9e92e09e3acbaa`
- local `libllama.so` sha256 `7f1aab8f9f74ea648909858892f47ac0fc6858e5898d781e75dd59a35b8fb495`
- local `libggml-base.so` sha256 `46df58ba16cd99d09631d3c25350cccf26722f48d051762088919fdf844bbb1d`
- local `libggml-cpu.so` sha256 `270dbf3255d7c419316d245d2695c697b5caca790c43e7106dbbd2c380edad74`

versus the committed reports:

- `docs/qualification/stories260k-spm.json` records reference binary
  `63157c10ff9ded0916d557ec88ac5b58c6eacc76b7180153281589c6f82fce4f` and
  `libllama.so.1` `7595b2337ce2401cec9b493d5e5458eae50acb4c3dedf1b0504ef3079769ccfd`
  (plus `libggml.so.1`, `libggml-base.so.1`, `libggml-cpu.so.1` entries).
- `docs/qualification/qwen2.5-0.5b-tokenizer.json` records reference binary
  `814c41bba8b62fe6fdcc1a4f25bced3c721939a3410975cf37d05ce1c816613b` with the same
  `libllama.so.1` hash and the same three ggml library hashes as above.

So this build can ground **new** differentials, provided the report records these
distinct hashes and states that the reference is revision-identical but not
hash-identical to the v1 report references. It cannot retroactively validate a v1
report. Do not claim otherwise.

### 2.3 HF `tokenizers` as a second reference

`target/qualification-env/bin/python` already has `tokenizers 0.22.2`, so a
`tokenizer.json`-driven reference is available offline. Two caveats:

- It only applies where a `tokenizer.json` exists. Mistral/TinyMistral has one;
  Gemma 3 270M in this repo exists only as GGUF, so HF cannot serve as reference
  for the Gemma profile at all.
- On Mistral it **disagrees** with llama.cpp on 31/56 texts (section 1.5). Using it
  as a second oracle would produce a red differential on correct code. It is
  usable to *characterise* the fork, not to grade the implementation.

### 2.4 A third option that does not require a trust decision

The existing pattern already has a form that needs no external oracle for
regression purposes: freeze captured vectors as fixtures and assert against them.
`crates/rci-tokenizer/tests/fixtures/stories260k-spm.json` holds 512 tokens, 884
encode cases and 1,029 decode cases, each recording `text`, `add_bos`, `add_eos`,
`skip_special`, `tokens`, `decoded_bytes`, `rendered_bytes`, with the reference
revision, model hash, binary hash, library hashes and generator hash in the header.
That header is what makes the fixture auditable. Any new Gemma/Mistral fixture must
carry the same header fields, plus the honest revision-vs-hash caveat from 2.2.

## 3. Chat template subset required

### 3.1 Neither artifact in this repo ships a template

- Gemma 3 270M GGUF: 33 keys, no `tokenizer.chat_template` (verified above).
- TinyMistral: 22 keys, no `tokenizer.chat_template`; `tokenizer.json`,
  `config.json` and `transformers-reference.json` in
  `target/qualification-models/tinymistral/` contain no `chat_template` field.

Worse for Mistral specifically: TinyMistral is a **base** model. The upstream card
for `afrideva/TinyMistral-248M-GGUF` at the pinned revision
`0f29010c4bb4fb72d9df79e7b3212b3987cbd84d` names
`base_model: Locutusque/TinyMistral-248M` and describes it as "A pre-trained
language model ... This model isn't intended for direct use but for fine-tuning on
a downstream task." Its `tokenizer_config.json` has **no** `chat_template` key (read
this session). So there is no family template for the model actually under test.

The Mistral conversational template quoted in 3.2 is therefore from
`mistralai/Mistral-7B-Instruct-v0.3` `tokenizer_config.json` (read this session;
its `chat_template` string is byte-identical, 4,025 bytes, to the copy used for the
render check below). It is *a* Mistral-family template, not *this model's* template.
Any golden test must say which one it pins.

Consequently llama.cpp is not a template oracle here either: `/apply-template`
returns ChatML for both models
(`{"prompt":"<|im_start|>user\nhi<|im_end|>\n<|im_start|>assistant\n"}`) and `/props`
reports the same ChatML string as `chat_template`. That is llama.cpp's hardcoded
fallback, not either family's template.

### 3.2 Mistral template, quoted

Verbatim head and tail of the 4,025-byte template:

```
{%- if messages[0]["role"] == "system" %}
    {%- set system_message = messages[0]["content"] %}
    {%- set loop_messages = messages[1:] %}
{%- else %}
    {%- set loop_messages = messages %}
{%- endif %}
{%- if not tools is defined %}
    {%- set tools = none %}
{%- endif %}
{%- set user_messages = loop_messages | selectattr("role", "equalto", "user") | list %}
```

```
        {{- '[TOOL_RESULTS] {"content": ' + content|string + ", " }}
        {%- if not message.tool_call_id is defined or message.tool_call_id|length != 9 %}
            {{- raise_exception("Tool call IDs should be alphanumeric strings with length 9!") }}
        {%- endif %}
        {{- '"call_id": "' + message.tool_call_id + '"}[/TOOL_RESULTS]' }}
    {%- else %}
        {{- raise_exception("Only user and assistant roles are supported, with the exception of an initial optional system message!") }}
    {%- endif %}
{%- endfor %}
```

It also contains `{%- set ns = namespace() %}`, `{%- set ns.index = 0 %}`, a
modulo parity check `(message["role"] == "user") != (ns.index % 2 == 0)`, and
JSON construction by string concatenation with a `|string` filter.

### 3.3 Gemma 2 template, quoted in full

591 bytes, fetched as base64 from the pinned revision, decoded verbatim (the
string literal contains real newlines, shown here as `\n` for legibility; the
committed template has them as literal newline characters):

```
{{ bos_token }}{% if messages[0]['role'] == 'system' %}{{ raise_exception('System role not supported') }}{% endif %}{% for message in messages %}{% if (message['role'] == 'user') != (loop.index0 % 2 == 0) %}{{ raise_exception('Conversation roles must alternate user/assistant/user/assistant/...') }}{% endif %}{% if (message['role'] == 'assistant') %}{% set role = 'model' %}{% else %}{% set role = message['role'] %}{% endif %}{{ '<start_of_turn>' + role + '\n' + message['content'] | trim + '<end_of_turn>\n' }}{% endfor %}{% if add_generation_prompt %}{{'<start_of_turn>model\n'}}{% endif %}
```

### 3.4 Gemma 3 template: not established

The Gemma 3 template could not be obtained, and is **not** inferred from the Gemma 2
one above:

- `huggingface.co/google/gemma-3-270m-it/raw/main/tokenizer_config.json` returns
  HTTP 401, "Access to model google/gemma-3-270m-it is restricted".
- the pinned llama.cpp tree's `models/templates/` directory listing (complete, 86
  entries, fetched from the GitHub contents API at the pinned revision) contains no
  Gemma 3 template. The only Gemma entries are `google-gemma-2-2b-it.jinja`,
  `google-gemma-4-31B-it.jinja` and `google-translategemma-4b-it.jinja`.
- `models/templates/google-gemma-3-27b-it.jinja` returns 404 at that revision.

Therefore: the Gemma 3 270M chat template is **not established**. Any claim that
Gemma 3's template is "the Gemma 2 template plus a system-message block" would be
an inference, and is explicitly not made here.

### 3.5 The subset an honest implementation must support

Union required by the two templates above (Mistral Instruct v0.3, Gemma 2 2B-it):

| feature | used by | notes |
| --- | --- | --- |
| variable interpolation `{{ expr }}` | both | expressions include `+` string concatenation |
| `if` / `elif`-free `else` / `endif` | both | |
| `for ... in messages` / `endfor` | both | |
| `loop.index0` | both | needs a real loop object |
| `{% set %}` (scoped) | both | reassigns `messages`, `role`, `content` |
| `namespace()` and attribute assignment (`ns.index = 0`) | Mistral | the only mutable-across-loop construct |
| filters: `trim`, `tojson`, `length`, `string`, `selectattr` | both / Mistral | `selectattr("role","equalto","user")` needs an operator test |
| `is defined` / `is not defined` / `is none` | Mistral | `tools is not defined` |
| `raise_exception(...)` as a call in output position | both | must abort rendering, not print |
| subscripting and slicing: `out[:-1]`, `messages[0]['role']`, `messages[1:]` | both | |
| `{%- -%}` whitespace control | Mistral (throughout) | changes bytes; a naive `{{}}` replace cannot reproduce it |

**A `{{ }}`-only string-substitution implementation is provably insufficient**: both
templates branch on `messages[0]['role']` and loop with `loop.index0`, and Mistral's
whitespace control depends on `{%-`.

### 3.6 Rendering is feasible here, with an exact-bytes caveat

The pinned `Jinja2 3.1.6` renders the Gemma 2 template, reproduced:

- `messages=[{"role":"user","content":"hi"}], add_generation_prompt=True` ->
  `'<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\n'`
- `messages=[{"role":"user","content":"  hi  "},{"role":"assistant","content":"yo"}]`
  -> `'<bos><start_of_turn>user\nhi<end_of_turn>\n<start_of_turn>model\nyo<end_of_turn>\n'`
  (the `|trim` filter is what removes the surrounding spaces)
- a `system` first message raises `System role not supported`, as the template says.

Caveat that decides the exit criterion at `docs/V3.md:162-163`: rendering a template
with default Jinja settings that omit whitespace control preserves template
whitespace verbatim. Rendering the same Gemma-family template with
`trim_blocks=True, lstrip_blocks=True` produces extra leading blank lines
(`'\n\n\n\n    <start_of_turn>user\n...'`). Golden tests must therefore pin the
exact rendered bytes and the exact environment flags; "it looks right" is not a
pass.

## 4. Per-deliverable answers, and where each stands

The four deliverables are at `docs/V3.md:150-157`; exit criteria at `:159-164`. The
support-matrix rows that would change are `docs/SUPPORT_MATRIX.md:20`
(Mistral, currently "Token IDs only; old converted tokenizer metadata is
unsupported") and `:21` (Gemma, currently "Token IDs only; no Gemma
tokenizer/chat qualification"). Per `docs/V3.md:164`, both rows stay as they are
until a qualification report exists.

**D1 - Text profiles (`docs/V3.md:150-152`).** Two very different situations.
Mistral is nearly done: the qualified score-based SPM with byte fallback reproduces
the pinned reference on 44/44 texts once the loader stops rejecting
`tokenizer.ggml.merges` and the byte/unknown typing is normalised; the remaining
work is loader policy and a fixture capture. Gemma needs real code: a
user-defined kind, a literal longest-prefix partition stage ahead of the merge,
acceptance of type 4, and a decision about the missing type-2 unknown token. The
merge loop itself is already correct for Gemma. One structural caveat: Gemma has
262,144 tokens, so the retained-vocabulary budgets at
`crates/rci-tokenizer/src/spm.rs:93-160` and the `max_piece_bytes` /
`max_vocabulary_bytes` limits must be checked against a 262k vocabulary, not the
512-token fixture.

**D2 - Special-token parsing (`docs/V3.md:153-154`).** Feasible. The "unsupported
normalizer/pretokenizer maps still reject rather than guess" half is already
satisfied and must be preserved: the whitelist at
`crates/rci-runtime/src/llama_tokenizer.rs:124-143`, the `pre` check at `:154-158`,
and the `remove_extra_whitespaces`/`clean_spaces` rejection at `:146-152` all
reject. The parsing half needs the user-defined kind from D1 to be correct. Captured
reference matrix for Gemma (`parse_special` 0 -> 1), all read this session:

| input | `parse_special=0` | `parse_special=1` |
| --- | --- | --- |
| `<mask>` | `[236820, 1080, 236813]` | `[4]` |
| `<pad>` | `[236820, 13039, 236813]` | `[0]` |
| `<eos>` | `[236820, 211827, 236813]` | `[1]` |
| `<start_of_turn>` | `[236820, 3041, 236779, 1340, 236779, 887, 236813]` | `[105]` |
| `<end_of_turn>` | `[236820, 643, 236779, 1340, 236779, 887, 236813]` | `[106]` |
| `<unused0>` | `[236820, 63634, 236771, 236813]` | `[6]` |
| `<unused6241>` | `[236820, 63634, 236825, 236778, 236812, 236770, 236813]` | `[262143]` |
| `[multimodal]` | `[5]` | `[5]` |
| `</footer>` | `[237]` | `[237]` |
| `  ` | `[138]` | `[138]` |
| `<end_of_image>` | `[256000]` | `[256000]` |

The last four rows are the important ones: type-4 pieces are recognised with
`parse_special=0`, which is exactly the behaviour `qwen.rs:305-310` already
documents for user-defined tokens and the current SPM path does not have (it emits
`<mask>` -> `[2, 236820, 1080, 236813]`, reproduced).

**D3 - Chat orchestration (`docs/V3.md:155-156`, exit criteria `:162-163`).**
Split verdict. The library and a Jinja subset (3.5) are implementable, and the
rendering is verifiable against the pinned Jinja2. But the exit criterion requires
golden tests per family, and for Gemma 3 the template text itself is unobtainable
(3.4) - HF-restricted and absent from the pinned llama.cpp tree. You cannot
golden-test a template you do not have. Passing Gemma 2's template off as Gemma 3's
would be exactly the silent fabrication the criteria are written to prevent.

**D4 - Refusal path (`docs/V3.md:157`).** Feasible and, in a sense, already
demonstrable: the codebase rejects unknown tokenizer metadata loudly and specifically
(`crates/rci-runtime/src/llama_tokenizer.rs:124-158`; error text captured above for
both models). What is missing is the chat-side equivalent: a documented, tested
refusal when a model has no template, which is the *default* state of both artifacts
in this repo (3.1). That is cheap and needs no external reference.

## Completable here

| # | Deliverable (`docs/V3.md`) | Verdict | Reason |
| --- | --- | --- | --- |
| D1 | Text profiles, Mistral (`:150-152`) | **Feasible** | Pinned reference reachable (`llama-server` at `REFERENCE_REVISION` `59b7165`, `/tokenize`); existing SPM algorithm reproduces reference 44/44 texts on this GGUF. Work is loader-policy (accept/ignore `tokenizer.ggml.merges`) plus fixture capture. Caveat: reference is revision-identical but not hash-identical to the committed report hashes, so the report must record local hashes and say so. Also: the "SentencePiece" label at `docs/V3.md:150` does not match `tokenizer.json` (real BPE with 58,980 merges) and HF `tokenizers` disagrees with llama.cpp on 31/56 texts - the reference choice must be documented. |
| D1 | Text profiles, Gemma 3 (`:150-152`) | **Feasible, with new code** | Reference reachable and behaviour fully characterised. Requires: a user-defined token kind (type 4 = 165 tokens), a literal longest-prefix partition stage ahead of the score merge, acceptance of `tokenizer.ggml.add_sep_token`, and a policy for the absent type-2 unknown token (id 3 is control; llama.cpp overrides and warns, we currently reject at `spm.rs:123-125`). Not a metadata-only change: remapping 4 -> 1 loads but mis-encodes, reproduced. Also verify 262k-vocabulary budgets. |
| D2 | Special-token parsing (`:153-154`) | **Feasible** | Reference `parse_special` 0/1 matrix captured for 11 probes including type-4 pieces; rejection of unsupported normalizer/pretokenizer maps already exists (`llama_tokenizer.rs:124-158`). Depends on D1's user-defined kind for correct Gemma behaviour. |
| D3 | Chat orchestration (`:155-156`) + golden tests (`:162-163`) | **Blocked for Gemma 3; feasible for Mistral-family, with a provenance caveat** | Gemma 3's template was **not established**: HF `google/gemma-3-270m-it` is 401-restricted, and the pinned llama.cpp `models/templates/` tree (86 entries, complete listing) has no Gemma 3 template (`google-gemma-3-27b-it.jinja` 404). llama.cpp cannot substitute: `/apply-template` returns ChatML for both models. Golden tests require the template, so this deliverable cannot be closed here for Gemma 3. For Mistral, the only obtainable template is `Mistral-7B-Instruct-v0.3`'s, and the model under test (TinyMistral) is a **base** model whose `tokenizer_config.json` has no template at all - so a Mistral golden test would pin another model's template and must be labelled as such. The library and Jinja subset are implementable and renderable against pinned Jinja2 3.1.6. |
| D4 | Refusal path (`:157`) | **Feasible** | No external oracle needed. Tokenizer-side refusals already exist and are captured verbatim; the missing piece is the chat-side refusal for template-less models, which is the actual default state of both artifacts in this repo. |

Net: D1 (Mistral), D2 and D4 are completable here. D1 (Gemma 3) is completable but
is real implementation work, not a metadata patch. D3 is implementable but its exit
criterion is **blocked for Gemma 3** because the template text cannot be obtained in
this environment from any source that was actually readable.

## Appendix: reproduction commands used for the numbers above

Reference ID capture (per model, with the pinned build):

```
llama-server -m target/qualification-models/gemma-3-270m-Q8_0.gguf --port 18100
curl -sS -X POST http://127.0.0.1:18100/tokenize \
  -H 'content-type: application/json' \
  -d '{"content":"a  b","add_special":false,"parse_special":false,"with_pieces":true}'
```

Our-side comparison (an SPM-only build of the same GGUF with `token_type` rewritten
in a scratch copy; `N` = 44 non-NUL texts):

```
./target/debug/examples/llama-tokenize <rebuilt.gguf> "hello world"
```

HF side (Mistral only):

```
./target/qualification-env/bin/python -c "from tokenizers import Tokenizer; ..."
```

These are research commands, not a committed harness. The committed harness must be
the existing `scripts/generate_spm_fixtures.py` pattern, extended with the fixture
header fields described in section 2.4.
