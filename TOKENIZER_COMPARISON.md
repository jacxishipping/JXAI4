# Tokenizer comparison: Mistral

Scope: audit section 2. All commands were executed on this host, 2026-12-08.
Read-only: no source file, pin, or qualification behavior was changed.

## 1. Reproduced: the two references disagree

**Setup**

| Item | Value |
|---|---|
| HF implementation | `tokenizers 0.22.2` |
| llama.cpp implementation | LM Studio 2.86.0 build, `llama-server --version` -> `1.1.0-dev (build 1, commit 59b7165)` |
| llama.cpp revision | `59b716523f1ba73be12a9f0f51eb4c072b7fa523` = `scripts/qualify_llama.py:18` |
| Model | `target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf` |
| HF tokenizer | `target/qualification-models/tinymistral/tokenizer.json` |
| Python | `target/qualification-env/bin/python` |

The binary's reported commit is the pinned revision truncated to 7 chars, so this
is a *revision-correct* reference (it is not hash-identical to the committed
reports, per `docs/W2_RESEARCH.md:19-22`).

**Reproduce**

```bash
# terminal 1
/root/.lmstudio/extensions/backends/llama.cpp-linux-x86_64-avx2-2.86.0/llama-server \
  --model target/qualification-models/tinymistral/tinymistral-248m.q8_0.gguf \
  --host 127.0.0.1 --port 18080 --threads 1 --parallel 1 --ctx-size 512

# terminal 2
target/qualification-env/bin/python audit/mistral_tokenizer_diff.py \
  --tokenizer target/qualification-models/tinymistral/tokenizer.json \
  --output audit/tokenizer_diff_results.json
```

**Corpus provenance.** The original 56-string corpus was not retained in the repo
(no file contains it; session search returned nothing). Four strings are quoted
verbatim in `docs/W2_RESEARCH.md:288-291` and are reproduced exactly; the
remainder is a documented reconstruction. Machine-readable output:
`audit/tokenizer_diff_results.json`.

**Measured result (84 texts)**

| Metric | Value |
|---|---|
| Agreement | 64/84 |
| Mismatch | 20/84 |
| Agreement | **76.19%** |
| The 4 quoted strings | **4/4 mismatch** - all four known disagreements reproduce exactly |

The four quoted disagreements reproduce with identical IDs:

| text | HF `tokenizers` | llama.cpp |
|---|---|---|
| `The quick brown fox` | `[415, 2936, 9060, 285, 1142]` | `[415, 2936, 9060, 12459, 28744]` |
| `antidisestablishmentarianism` | `[2725, 313, 278, 374, 27753, 466, 9459, 1443]` | `[6891, 2021, 9221, 1231, 12243, 9459, 1443]` |
| `  hello  ` | `[259, 6312, 28709, 259]` | `[2287, 21558, 259]` |
| `▁high` | `[28705, 1486]` | `[259, 9301]` |

Mismatch categories observed:

1. **Prefix-space + word merge** (largest class): `' hello'`, `' a'`, `'fox'`, `'▁fox'`, the long paragraph.
2. **Mid-word re-segmentation**: `'Tokenization is hard.'`, `'Supercalifragilistic'`, `'running runners ran'`.
3. **Special-token parsing**: `'<s>[INST] ...'` - llama.cpp parses `<s>` as text/control tokens, HF treats it as an added special token (id 1).
4. **Whitespace runs**: `'a  b'` - llama.cpp `[264, 259, 28726]`, HF `[264, 28705, 287]`.

## 2. Why they disagree - the mechanism, proven

Naive explanation "HF applies merge ranks, llama.cpp merges greedily by score" is
**incomplete**. Three facts, each established by experiment:

**Fact 1 - the GGUF's scores are all zero.**

Parsed directly from the GGUF metadata: `tokenizer.ggml.scores` has
**32005 entries, all exactly `0.0`** - one distinct value. So llama.cpp's merge
priority, which orders candidate pairs by token score, is *degenerate* for this
model: every pair ties. Any claim that llama.cpp is faithfully executing a
score-ranked SPM merge cannot be the whole story on this file.

**Fact 2 - llama.cpp is not using `tokenizer.json`'s merge table.**

For every mismatching text I listed llama.cpp's adjacent output pieces and looked
each pair up in the 58,980-entry merge table:
**215 of 215 adjacent pairs have no merge entry.** Examples: it emits
`'▁The''▁quick'`, `'▁fo''x'`, `'▁anti''dis'` - none of which is a possible
rank-merge product. HF, by construction, only ever outputs pieces produced by
applying ranks.

**Fact 3 - no information is lost.**

Concatenating the pieces back to characters: **83/84 texts reconstruct
identically** for both implementations (the one exception is the `<s>` special
token, where HF emits a single added-token id). The disagreement is pure
*segmentation*, not corruption.

**The `fox` case, concretely.** HF merges `o`+`x` -> `ox` (rank **1702**) before
`fo`+`x` (rank **48732**), so it can never produce `fo`+`x`. llama.cpp produces
`'▁fo','x'`. Both decode to `fox`.

So the correct statement is: **the two implementations are driven by different
merge tables and different vocabulary interpretations.** llama.cpp derives its
merges from the GGUF (whose scores are flat), HF from `tokenizer.json`'s ordered
rank list. They agree on simple text and diverge wherever the orderings differ.

## 3. Vocabulary and pipeline interpretation

From `tokenizer.json` (`audit/tokenizer_diagnose.py`):

| Field | Value |
|---|---|
| `model.type` | **BPE** (not Unigram, not SentencePiece) |
| `byte_fallback` | `true` |
| `unk_token` | `<unk>` |
| `merges` | 58,980 |
| `vocab` | 32,000 (no duplicate ids) |
| `normalizer` | `Sequence[Prepend("▁"), Replace(" " -> "▁")]` |
| `pre_tokenizer` | **null** |
| `decoder` | `Sequence[Replace("▁"->" "), ByteFallback, Fuse, Strip(" ", start=1)]` |
| `post_processor` | `TemplateProcessing` inserting `<|bos|>` |

The GGUF, independently: `tokenizer.ggml.model = 'llama'`,
`tokenizer.ggml.pre` **absent**, `tokenizer.ggml.merges` present with 58,980
entries, 32,005 tokens/scores.

`pre` absent is why llama.cpp selects its SPM-style path: that is a property of
the metadata, not a judgement about the algorithm.

## 4. The seven questions

**Q1. Why do they disagree?** Different merge tables (Fact 2) plus a degenerate
score ordering (Fact 1). Not a bug in either.

**Q2. Which matches the authoritative model assets?** The assets are
*contradictory*: `tokenizer.json` declares BPE with merge ranks, while the GGUF
carries `model=llama`, no `pre`, flat scores and the same 58,980 merges. Neither
implementation "matches the assets" - each consumes a different one. This is the
finding the owner must decide on.

**Q3. Which matches the intended deployment target?** Depends on the target:
deploying with HF assets favours `tokenizers`; deploying with the GGUF favours
llama.cpp. Both are in scope for this project, which is exactly why it is a
decision and not a bug.

**Q4. Does it affect generated output?** **Yes.** Different IDs are different
embeddings - the model cannot produce the same logits from `[12459, 28744]` as
from `[285, 1142]`, even though both decode to `fox`. Any claim that this is
cosmetic is wrong.

**Q5. Does it affect prefill equivalence?** **Yes**, for the same reason:
prefill consumes token IDs. A prefill comparison is only meaningful between
runs that used the same tokenizer.

**Q6. Does it cause compatibility problems with existing model repositories?**
**Yes** - most published Mistral-family repos ship `tokenizer.json` built for
HF `tokenizers`, while GGUF conversions are consumed by llama.cpp. A user moving
between the two formats can get different IDs for the same prompt.

**Q7. Can it be a separate compatibility mode?** **Yes, and this is the
technical crux.** The two behaviors are separable:
- *HF mode*: normalizer + rank-merges from `tokenizer.json`.
- *llama.cpp mode*: the GGUF merge/score path.
Both operate on the same vocabulary, and the existing SPM decoder already
reproduces the llama.cpp reference **44/44** on this GGUF
(`docs/W2_RESEARCH.md:273`). So supporting both is a matter of two merge-table
drivers behind one interface - not two tokenizer implementations.

## 5. Recommended answers

| Question | Recommendation | Confidence |
|---|---|---|
| Canonical Mistral reference | **llama.cpp for GGUF-loaded models; HF for HF-asset-loaded models** - reference follows the asset, and is recorded in every report | 75% |
| Support both behaviors? | **Yes**, as explicit modes, never auto-detected silently | 80% |
| Selected by | **Explicit configuration**, defaulting by asset origin (GGUF -> llama.cpp, `tokenizer.json` -> HF); not by backend | 70% |
| Can `tokenizer.json` alone reproduce the desired behavior? | **Only for HF mode.** llama.cpp mode additionally needs the GGUF (merges + the `model`/`pre` metadata that selects the path) | 85% |
| Is custom Rust logic necessary? | **Yes** for Mistral text support at all - currently `tokenizer.ggml.merges` is rejected (`docs/W2_RESEARCH.md:52`). The SPM algorithm itself already exists and matches 44/44 | 90% |
| Performance implications | Both modes are BPE over a 32k vocab; the rank map is a hash lookup. No measured difference yet - **UNVERIFIED**, no benchmark run | 30% |
| Long-term maintenance cost | **Moderate**: two merge drivers + a fixture per mode. The expensive part is fixtures, not code | 60% |

**Do not** resolve this by picking the easier one. The two produce different
model inputs, and the choice must be recorded per qualification report.

## 6. What is still uncertain

- The original 56-string corpus is lost; my 84-text corpus reproduces the 4
  published disagreements but the exact 31/56 figure cannot be re-derived
  against the identical text set. **UNVERIFIED** at the level of "31 of the
  original 56".
- Why the GGUF's scores are flat (a converter artifact? deliberate?) is unknown.
  It suggests the GGUF was produced by a converter that does not carry SPM scores.
- Per-merge-rank performance was not measured.

## 7. Regression fixtures

`audit/tokenizer_diff_results.json` contains every text with both id sequences
and an `agree` flag, and is suitable as a fixture: it pins the four published
disagreements exactly, plus 16 further disagreements and 64 agreements.
