# P0-5B — real Mistral corpus parity: **FAILED**

Status: **Failed, not Deferred.** Recorded 2026-12-08.
The release gate stays closed. `3.0.0` remains untagged and unpublished.

This document exists because the *reason* P0-5B was deferred turned out to be
wrong. It was recorded as "blocked on genuine Mistral `tokenizer.json`/GGUF, not
available on this host" (`docs/API_BASELINE_PROVENANCE.md:128`). The asset is
available. The real gap is in this repository's implementation, and that is a
different and more actionable problem.

Nothing here changes a previous checkpoint's evidence. The earlier
"Deferred — no asset" classification was accurate given what was known at
`5797f4b`; this supersedes it on new evidence rather than rewriting it.

## 1. The asset, pinned

`mistralai/Mistral-7B-v0.1` `tokenizer.json`, 1,795,303 bytes:

```
sha256  fc4f0bd70b3709312d9d1d9e5ba674794b6bc5abc17429897a540f93882f25fc
revision 17688039ea7b  (immediately before PR #158)
```

Immutable: the file is not LFS-backed, so the repo revision plus the byte hash
together pin it. Fetch by revision, not by `main`.

## 2. The revision trap (the reason the first attempt looked wrong)

The same model id serves **two different tokenizers**:

| | pre-#158 (`fc4f0bd7`) | post-#158 (`11c08db2`) |
|---|---|---|
| normalizer | `Sequence[Prepend("▁"), Replace(" "→"▁")]` | `None` |
| pre_tokenizer | `null` | `Metaspace(scheme=first, split=false)` |
| reproduces the 84 recorded rows | **84/84** | 70/84 |

PR **#158, "Align tokenizer with mistral-common"** (2024-07-03) replaced the
tokenizer. The reference rows in `docs/W2_RESEARCH.md:288-291` and
`audit/tokenizer_diff_results.json` were captured against **pre-#158**, with
`tokenizers 0.22.2`. Grading against post-#158 makes four correct rows look
wrong. Any P0-5B run that pins only `modelId` is unreproducible.

**The reference rows are correct.** They reproduce 84/84 under the pinned
`tokenizers 0.22.2` given the pre-#158 asset.

## 3. The defect: this crate cannot load either real revision

`crates/rci-runtime/src/hf_tokenizer.rs` rejects both, for different reasons:

| Asset | Error | Site |
|---|---|---|
| pre-#158 | `UnsupportedPreTokenizer { found: "None" }` — `pre_tokenizer: null` | `hf_tokenizer.rs:91-95` |
| post-#158 | `UnsupportedPreTokenizer { found: "Metaspace with prepend_scheme \"first\"" }` | `hf_tokenizer.rs:124` |

Two independent gaps:

1. **No normalizer stage.** `crates/rci-tokenizer/src/hf.rs:217-243` implements
   only the Metaspace step. The pre-#158 model's behaviour depends on
   `Prepend("▁")` running *before* `Replace`, and no such stage exists in this
   crate. This is the substantive gap, not a declaration check.
2. **Pre-tokenizer declarations are rejected, not handled.** `pre_tokenizer: null`
   and `prepend_scheme: "first"` / `split: false` are both legal upstream and both
   unsupported here (`hf_tokenizer.rs:124,129-133`).

`docs/W2_RESEARCH.md:280-283` already identified the `Sequence[Prepend, Replace]`
normalizer as the shape of the reference pipeline. It was never implemented.

## 4. Measured parity

Engine behaviour modelled from `hf.rs:217-243`, graded against the validated
reference over all 84 corpus rows:

| Configuration | Match |
|---|---|
| `split=true` | 50/84 |
| `split=false` | 51/84 |
| reference (`tokenizers 0.22.2`, pre-#158) | **84/84** |

The 9-case fixture in `crates/rci-tokenizer/tests/fixtures/` passes because it
agrees with this crate's own conditional-prepend behaviour; it does not exercise
the normalizer path, so it cannot detect this gap. A fixture that encodes the
implementation's own convention is not a parity baseline.

### A note on the earlier "2 of 4" claim

An intermediate reading compared the four W2 rows against the **post-#158** asset
and concluded two reference rows were wrong. That was an error in the comparison,
not in the reference: the pre-#158 asset reproduces all four. Recorded here so the
mistake is not rediscovered, and so no one cites the 4/4-vs-2/4 reading as
evidence that the baseline is faulty. It is not.

## 5. What is NOT claimed

- No runtime validation of Mistral inference. A tokenizer is not a model.
- No GGUF checkpoint was involved; this is tokenizer parity only.
- No promotion of P0-5A. It remains **Implemented, not Validated**: its engine
  cannot consume the real asset.
- No change to `crates/`, `Cargo.*`, or any API baseline. This is documentation.

## 6. To close this properly

Not started, owner authorization required. In dependency order:

1. Implement the normalizer stage (`Sequence[Prepend, Replace]`) so the pre-#158
   pipeline is expressible.
2. Accept `pre_tokenizer: null` and `prepend_scheme: "first"`, `split: false`.
3. Add a parity test gated on the pinned asset hash, following the
   `#[ignore = "requires pinned RCI_..."]` convention, with
   `RCI_MISTRAL_TOKENIZER_SHA256` refusing to re-baseline silently.
4. Drive the 84-row differential to 84/84 before any claim of parity.
5. Record a **new** checkpoint with the asset hash, revision, toolchain and
   measured results. Do not amend `5797f4b`.

## 7. Reproducing this

Evidence and a self-contained oracle (assets, hashes, and the grading script) are
stored outside the repository at `/root/jxai4-evidence/p0-5b/`:

```
python3 p0_5b_oracle.py      # prints the tables above; exits non-zero if the
                             # reference stops being reproducible
```

It runs the real `tokenizers` 0.22.2 library as the oracle, rather than
re-deriving behaviour by hand, so the comparison does not depend on trusting
either this crate or a transcription. It needs the repo's pinned qualification
interpreter (`target/qualification-env/bin/python`, see
`docs/W2_RESEARCH.md:22-26`).
