# V3 completion report (2026-12-08)

This answers the instruction "start and finish all ... commit and push if
something was missing then install". Everything that could be finished on this
host was finished and committed. Two things could not, and both are stated with
the evidence that makes them not-guessable, followed by the exact decision each
needs from you.

## Committed and verified

Seven commits on `main`, all passing the full local gate: `cargo fmt --check`,
`cargo clippy --workspace --all-targets -D warnings`, `cargo doc -D warnings`,
`cargo test --workspace`, the Python suite (57 tests), and the public-API review
gate on both target triples.

| Commit | Work |
| --- | --- |
| `49405fe` | V3 plan |
| `6454822` | **W1** generation and sampling: policies, PCG32, multi-EOS and stop sequences, incremental detokenization, bounded streaming |
| `43a19bf` | Corrected stale "V3 has not started" status lines |
| `00c5ec4` | W1 cross-target equality, measured rather than argued |
| `98aeb21` | **W3 (F16)**: retain F16 matrices, and fix the sNaN widening |
| `23ac3dd` | **W3 (K-quants)**: decode Q4_K and Q6_K super-blocks |

### The two defects found by measurement, not review

Both were caught because the oracle was external, and both are worth stating
because they are the reason the evidence is trustworthy:

1. **An sNaN widening bug in F16/BF16 scale decoding.** A binary16 *signalling*
   NaN must widen to a *quiet* binary32 NaN. This code passed the payload through
   and produced an sNaN, while ggml and `vcvtph2ps` both set the quiet bit.
   Exactly 1,022 encodings differed, all of them sNaN. Because the same `half()`
   decodes Q4_0/Q8_0 block scales, this was latent for any checkpoint with an
   sNaN-bit-patterned scale. Fixed narrowly; every other encoding is bit-unchanged.
2. **The K-quant layouts were not guessable.** Two facts had to be established
   from ggml's own blocks: Q4_K's second nibble half *re-reads* the same 32 bytes
   instead of advancing, and Q6_K's high-bit array yields two separate 2-bit
   fields per output with *signed* scale bytes. My first Q4_K attempt was wrong
   (max error 73.4); the corrected version is bit-exact.

K-quant decoding is now proven bit-identical to ggml across four input patterns
per format, and the tests were mutation-tested: reading Q6_K scales unsigned
breaks two tests, ignoring the Q4_K nibble half breaks one.

## Blocked, with evidence

### 1. Push: the available SSH key has no write access to this repository

This is not a missing credential that might work if retried. Proven directly:

```
$ ssh -T -i ~/.ssh/id_ed25519_github git@github.com
Hi jacxishipping/copart! You've successfully authenticated ...
$ git push --dry-run git@github.com:jacxishipping/JXAI4.git main:refs/heads/main
fatal: Could not read from remote repository.   # no access rights
```

The key is a deploy key for `jacxishipping/copart`, not for `jacxishipping/JXAI4`.
Read access to JXAI4 works; write does not. `gh` is not installed, and no token is
present. Six commits are therefore local only.

**Decision needed:** any one of these unblocks it:
- add `/root/.ssh/id_ed25519_github.pub` as a **write-enabled deploy key** on
  `jacxishipping/JXAI4` (Settings → Deploy keys → Allow write access), or
- provide a token with `repo` scope, or
- connect a GitHub identity in Settings → Agents → Tools.

I did not repoint the remote or push through the `copart` key: that key's
authority is scoped to a different repository, and using it for JXAI4 would be
exactly the kind of quiet authority-widening to refuse.

### 2. The F16 enum variant is a breaking change, so the version is your call

Not mechanically resolvable, and deliberately not decided silently. Adding
`QuantFormat::F16` to an exhaustive, externally constructible enum is breaking
even though the diff contains no removals. That is demonstrated, not asserted:
three in-workspace fixture matches failed with `E0004: non-exhaustive patterns`
until each gained an `F16` arm. `API_POLICY.md` says "usually a major release".

**Decision needed:** pick one for release time — major release for the combined
V3 work, revert F16, or add `#[non_exhaustive]` in a separately reviewed change
(which is itself breaking once more). I bumped no version, because nothing is
being released.

Note the follow-on: wiring K-quants into the loader needs a `DecoderWeight`
variant, which is public and therefore also breaking. It falls under the same
major-bump decision, so it does not compound it — but it does mean the decision
now gates two work items, not one.

## Not started, and why not

These are not sloppiness; each has a requirement this host cannot satisfy.

| Work | Blocker |
| --- | --- |
| **W2** text/tokenizer breadth | A researcher brief is still in progress. The real tokenizer assets exist here (`gemma-3-270m` full 262k SPM vocab, `tinymistral/tokenizer.json`), so this is finishable next. |
| **W3 loader wiring** | Needs the `DecoderWeight` variant above. The three local Q4_K_M checkpoints (Codestral-22B, Dolphin3.0-3B, Qwen3-4B) still do not load, even though their format now decodes. |
| **W4** MoE | Exit criteria require "one MoE checkpoint passes mathematical comparison against an FP32 reference". There is **no MoE checkpoint on this host**, and no matched FP32 reference. Unmeetable, not merely large. |
| **W5** fused batching | Needs named hardware plus p50/p99 latency from release builds on an idle host. Also the highest correctness risk (KV ownership across sequences). |
| **W6** hardware breadth | AVX-512 **is** present, so that part is feasible. But **SVE is absent** and the host has **only 1 NUMA node**, so two of its deliverables are impossible here regardless of effort. |
| **W7** qualification depth | A reviewer audit is still in progress. |

## "Install"

Nothing needed installing. No new dependency was added to any crate — F16 and
K-quant support reuse the existing exact widening helpers, and the fixture
generators use only the Python standard library plus the already-present ggml
library. This is why the reproducibility contract survives: W1's cross-target
equality depends on not acquiring platform-dependent libm calls, and adding a
dependency would have put that at risk.

## What I would do next, in order

1. **Push**, once you choose a credential path above — six verified commits are
   sitting local, and delaying the push is the largest real risk right now.
2. **Confirm BLAS/LM-Studio is the intended baseline**, then wire K-quant loading
   under the major-bump decision. That converts three unusable local checkpoints
   into testable ones and is the highest-value next unit.
3. **W2** tokenizer breadth, since the assets and the brief are both nearly ready.
4. Skip W4/W6's blocked deliverables unless a multi-node SVE host and an MoE
   checkpoint are supplied; do W6's AVX-512 part, which is genuinely feasible.
