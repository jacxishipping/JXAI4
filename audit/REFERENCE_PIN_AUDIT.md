# Reference pin audit

Scope: audit section 1. Read from source, 2026-12-08. Every pin in the repository,
what it gates, and whether it can drift unnoticed.

## 1. The pins

| Domain | Pin | Where | Enforced by |
|---|---|---|---|
| llama.cpp source revision | `59b716523f1ba73be12a9f0f51eb4c072b7fa523` | `scripts/qualify_llama.py:18` (`REFERENCE_REVISION`) | `qualify_llama.py`, `compare_prefill.py:26`, `generate_qwen_fixtures.py:21`, `checkpoint_intermediate_reference.py:37`, `generate_quant_fixtures.py:21` |
| llama.cpp binary | `1.1.0-dev (build 1, commit 59b7165)` | LM Studio 2.86.0 backend | reported binary version; recorded in reports |
| Quant fixture generator revision | `59b716523f...` (same) | `scripts/generate_quant_fixtures.py:12` | `:21` |
| Intermediate reference revision | `59b716523f...` (same) | `scripts/checkpoint_intermediate_reference.py:20` | `:37` |
| Gemma 3 model revision | `360e988e4c99209d62d171ca1a46aceb4b224791` | `scripts/gemma3_reference.py:16` | consumed by the Gemma 3 oracle |
| HF tokenizers | `0.22.2` | `docs/W2_RESEARCH.md:24` | installed in `target/qualification-env`; no lockfile in the repo |
| transformers | `4.57.3` | `docs/W2_RESEARCH.md:24` | same |
| torch | `2.9.1+cpu` | `docs/W2_RESEARCH.md:24` | same |
| Jinja2 | `3.1.6` | `docs/W2_RESEARCH.md:24` | same |
| numpy | `2.5.5` | this audit's environment | same |

Checkpoint identities are pinned separately by exact SHA-256 in
`docs/compatibility.json` (schema v2, `scope` states "Exact individually measured
GGUF artifacts, not general family or release support"):

| Repository | Revision | Purpose |
|---|---|---|
| `ggml-org/models` | `499bc8821c6b12b4e53c5bffcb21ec206f212d81` | four small Llama-family GGUFs |
| `Qwen/Qwen2.5-0.5B-Instruct-GGUF` | `9217f5db79a29953eb74d5343926648285ec7e67` | Qwen2 tokenizer/loader |
| `afrideva/TinyMistral-248M-GGUF` | `0f29010c4bb4fb72d9df79e7b3212b3987cbd84d` | Mistral SWA |
| `ggml-org/gemma-3-270m-GGUF` | `360e988e4c99209d62d171ca1a46aceb4b224791` | Gemma 3 |

## 2. What is well pinned

- **The llama.cpp source revision is a single constant**, imported rather than
  re-typed by fourteen scripts (`grep 'from qualify_llama import' scripts/*.py`),
  including `compare_prefill.py:15` and `generate_qwen_fixtures.py:11`.
  Each driver refuses to run if the checkout's `HEAD` differs, and
  `generate_qwen_fixtures.py:21` additionally refuses a dirty tree
  (`status --porcelain`).
- **Every report embeds the revision it was produced under**
  (`compare_prefill.py:73`, `checkpoint_intermediate_reference.py:107`,
  `generate_qwen_fixtures.py:55`), so a report can never be silently reused
  under a different pin.
- **Checkpoint identity is hash-based**, not name-based, matching the project's
  compatibility philosophy.

## 3. Gaps

1. **Python dependency versions are documented, not locked.** The pins live in
   prose (`docs/W2_RESEARCH.md:24`); the repository has no `requirements.txt`,
   `pyproject.toml`, or lockfile for the qualification environment. A rebuilt
   environment could differ while every document still claims `0.22.2`.
   *Mitigation:* any run that matters should record the installed versions
   (as `experiments/results.json` does here).
2. **The llama.cpp binary is not pinned by hash in a script**, only by the
   revision string and its self-reported version. The LM Studio build is
   identified by ggml library SHA-256 in `F16_QUALIFICATION.md:36`, but no
   script verifies it before use.
3. **`REFERENCE_REVISION` has never been updated** since its introduction in
   `89ecc3a` (`git log -L` shows one introduction, no edits). That is good
   discipline, but there is no written procedure for what a bump must re-run.
4. **Model revisions for the tokenizer JSON** (`tokenizer.json` next to the
   GGUF) are not separately pinned in `compatibility.json`; the file's own
   SHA-256 is not recorded there.

## 4. Update policy (recommendation D11)

**Versioned pin registry, and a bump requires re-qualification.**

1. Pins live in one place (already true for llama.cpp) and are imported.
2. A bump is a distinct commit that changes the pin **and** the reports that
   depend on it. Old reports keep their recorded revision and are never edited.
3. A bump requires re-running every differential and recording the new
   results; a report whose embedded revision does not match the current pin is
   stale and must be labelled as such.
4. Python dependencies should move from prose to a lockfile, so the environment
   is reproducible rather than described.

Confidence: 90%. Reversibility: easy.

## 5. UNVERIFIED

- That the installed binary exactly matches revision `59b7165` beyond its
  self-reported version string (no build provenance check exists here).
- Whether other hosts hold older reports produced under different pins.
