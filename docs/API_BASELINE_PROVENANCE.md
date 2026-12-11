# API baseline provenance

This repository keeps three API baselines. They are **not** interchangeable, and
they are **not** equally reproducible. This file exists so a future reviewer can
tell which of the three is evidence and which of the three is only a historical
observation.

A generated snapshot is **observational documentation**, never runtime validation
evidence. Nothing here promotes a crate, a kernel, or a tokenizer to `Validated`.

## Summary

| Baseline | Reproducible here? | Nature | Generating revision | Status |
|---|---|---|---|---|
| `docs/api/` (v1) | **No** | Historical observation of an earlier revision | `bac79680` — **absent** from this history | Historical, coherent, non-reproducible |
| `docs/api-v2/` (v2) | **Yes** (bytes reproduced) | Historical baseline, committed release evidence | `23ac3dd` for content; README names `89ecc3a` | Existing baseline, unchanged |
| `docs/api-v3/` (v3) | **Yes** (this commit) | Newly generated baseline | `3d1d0d3` | New, generated |

None of the three is runtime evidence.

## v1 — `docs/api/`

- **Not reproducible in this repository.** Its recorded generating commit
  `bac79680` (tag `v1.0.0`) is not in the object database. The history here is
  squashed to 50 commits with root `89ecc3a`.
- **It is coherent, not corrupt.** For `rci_runtime::decoder::QuantizedReport` it
  lists five scalar fields (`rci-runtime.txt:419-423`) and claims `Copy` (`:431`),
  `Eq` (`:426`) and `PartialEq` (`:427`). Every listed field type really is
  `Copy + Eq` — `QuantFormat` is both (`rci-quant.txt:44`, `:49`),
  `QuantizedOperation` is `Copy` (`rci-runtime.txt:235`), the rest are `usize` —
  so that exact five-field shape compiles cleanly. It is an **observation of an
  earlier five-field revision**, stale against current source.
- **Previously misdescribed.** An earlier version of
  `docs/P0_9_QUANTIZED_REPORT_DIFF.md` claimed this block "could never have
  compiled" and was "corrupted or hand-edited". That was wrong and was retracted
  in `3d1d0d3`. The mistake was comparing the v1 field list against *current*
  source instead of against the type v1 actually describes.
- **Correct handling:** keep unchanged as a historical record; never treat it as
  reproducible evidence; never regenerate *into* it.

## v2 — `docs/api-v2/`

- **Existing historical baseline. Preserved unchanged** by the v3 work; the
  owner's instruction was explicit that historical baselines must not be
  overwritten.
- **Its bytes are reproducible.** Regenerating at `23ac3dd` reproduces
  `docs/api-v2` exactly for both targets.
- **Known stale prose:** `docs/api-v2/README.md` still names `89ecc3a` as the
  generating revision although the committed bytes match `23ac3dd`. This is stale
  *prose*, not stale data. It is recorded here rather than edited, because editing
  a historical baseline's documentation would make it harder to audit.

### Important: `QuantizedReport` was already corrected in v2

The four added fields and the three removed impls (`Copy`, `Eq`, `PartialEq`) are a
**v1 → v2** change. They are already recorded in v2 and are **not** part of the
v2 → v3 delta:

| Comparison | `QuantizedReport` diff lines |
|---|---|
| v1 → v2 | 9 |
| v2 → v3 | **0** |

Confirmed on both `x86_64-unknown-linux-gnu` and `aarch64-unknown-linux-gnu`. v2
already records nine fields including
`kernels: Vec<rci_kernels::quantized::SelectionReport>`
(`docs/api-v2/x86_64-unknown-linux-gnu/rci-runtime.txt:457-465`) with zero
`Copy`/`Eq` impls for the type.

This matters because it means the P0-9 defect was a **stale v1 baseline being
consulted by CI**, not a missing change in the code or in v2. The code was already
correct and already captured.

## v3 — `docs/api-v3/`

Newly generated. Recorded provenance in `docs/api-v3/report.json`:

| Field | Value |
|---|---|
| generating revision | `3d1d0d3` (`3d1d0d386d2cc805d16447caf7420ebf9ccb983a`) |
| `rust_source_sha256` | `4f7a6a96ed1d0ebdee02571d9852a8443713fa21b29d3cb8b8796665c5e4146d` |
| toolchain | `nightly-2025-03-01` |
| compiler | `rustc 1.87.0-nightly (287487624 2025-02-28)`, LLVM 20.1.0 |
| renderer | `cargo-public-api 0.44.2` (pinned, unchanged) |
| omitted | `blanket-impls` |
| targets | `x86_64-unknown-linux-gnu`, `aarch64-unknown-linux-gnu` |
| files | 26 (13 crates × 2 targets) |

**Toolchain was not loosened to work around a host problem.** The host OpenSSL is
4.0.3, which `curl-sys` (a `cargo-public-api` dependency) cannot build against. The
pinned CLI version was kept and was built against a genuine OpenSSL **3.5.9**
prefix; equivalence with a pure-library rendering was *measured*, not assumed:

- CLI renderer vs library renderer at this revision: **26/26 files identical**,
  and `report.json` byte-identical.
- The official `scripts/public_api_snapshot.py` driver reproduces its own output
  and passes `--check` against the installed baseline.
- `Cargo.lock` was not modified and no dependency was patched.

**aarch64 is cross-generated, and only emulation-executed.** These snapshots were
produced by cross-compiling. The aarch64 test suite has since been executed under
qemu-user emulation (461/461 parity, `docs/AARCH64_QEMU_EXECUTION.md`), so it is no
longer true that no aarch64 code ever executed — but no aarch64 *hardware* has, and
emulation is not hardware validation. Classification:
*executed under qemu-user emulation, not ARM-hardware validated.*

## CI baseline selection

`.github/workflows/public-api.yml` previously selected the baseline with:

```python
"docs/api-v2" if version.startswith("2.") else "docs/api"
```

so workspace version `3.0.0` fell through to **v1**. CI compared current code
against a two-major-version-old observation and could never pass, which surfaced as
an unexplained API review failure rather than a missing baseline.

It now uses an explicit closed mapping keyed on the major version
(`1 → docs/api`, `2 → docs/api-v2`, `3 → docs/api-v3`) and **fails loudly** for an
unregistered major or a missing directory, instead of silently falling back.

## Classification (owner-approved)

| Item | Classification |
|---|---|
| P0-5A | Implemented, **not** Validated |
| P0-9 snapshot regeneration | Implemented / Verified-by-regeneration, **not** Validated |
| x86_64 regeneration | Verified by regeneration |
| aarch64 execution | **Executed under qemu-user emulation**, 465/465 test parity (461/461 at the 2026-12-08 checkpoint); **not** ARM-hardware validated — see `docs/AARCH64_QEMU_EXECUTION.md` |
| P0-5B | **Verified** — engine reproduces 84/84 pinned reference rows on the pinned pre-#158 asset; the corpus is partly reconstructed, so this is not a Mistral-inference validation; see `docs/P0_5B_TOKENIZER_PARITY.md` |
| Codestral logits | Deferred |

Generated documentation is never runtime validation evidence. The release gate
stays closed: no `3.0.0` tag, no publication.

### P0-5B reclassification (2026-12-08)

P0-5B was previously recorded as Deferred because the genuine Mistral
`tokenizer.json` was believed unavailable on this host. That premise was wrong:
the asset is fetchable and pinnable by revision. With the real asset in hand,
real-corpus parity was measured and **failed** — this repository's tokenizer
cannot load either published revision of that tokenizer, and its engine
reproduces 50-51 of 84 reference rows rather than 84.

This supersedes the Deferred classification on new evidence. It does not rewrite
the earlier checkpoint: at `5797f4b` the "no asset" status was accurate for what
was known then. Full record, including the asset-hash/revision trap that makes
this comparison reproducible, in `docs/P0_5B_TOKENIZER_PARITY.md`.

### P0-5B reclassification (2026-12-11)

The engine now reproduces all 84 pinned reference rows on the pinned pre-#158
asset (`sha256 fc4f0bd7...f25fc`), with `tokenizers 0.22.2` independently
reproducing the same 84/84 before grading. The classification moves from
**Failed** to **Verified** on that new evidence.

It is deliberately not "Validated": 80 of the 84 corpus texts are a documented
reconstruction, the asset is not committed, and no Mistral *inference* was run.
The parity test (`crates/rci-runtime/tests/mistral_tokenizer_parity.rs`) is
ignored by default and pinned by asset hash, refusing to re-baseline.
