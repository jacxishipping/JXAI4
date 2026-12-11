# Rust API and versioning policy

The **1.0.0 source SDK is accepted and published** at tag `v1.0.0`, commit
`bac79680ae7049f9cc230726d975fe25ef29f07e`, with exact-commit acceptance evidence.
The reviewed public Rust source API and documented semantic contracts are frozen
for compatible 1.x releases; a version string alone was not acceptance. Registry crate
publishing remains disabled because distribution is the complete source SDK.
The owner approved Apache-2.0 on 2026-12-04;
the repository license is in `LICENSE`, separately from external asset licenses.
The supported platform/model
scope is the [support matrix](SUPPORT_MATRIX.md), and the consumable integration
path is the [SDK guide](INTEGRATION_GUIDE.md).

## Distribution and compatibility boundary

The intended compatibility guarantee is a Rust source API. There is no stable C
ABI, dynamic-library ABI, foreign-language binding, serialized in-memory tensor
layout, or compatibility of Rust objects across compiler versions. Linux is the
initial supported OS. Rust 1.85 is the tested minimum compiler; native CI uses the
pinned toolchain. Neither other compilers nor arbitrary kernels/distributions are
qualified merely because compilation succeeds.

All thirteen packages currently share one workspace version and release together.
`rci-runtime` is the main application library. `rci-core` and `rci-scheduler` are
reserved empty crate boundaries, not implemented facade/scheduler APIs. Public
items in the other crates are usable Rust interfaces. The [candidate API review](API_REVIEW.md)
defines the proposed stable boundary; the release acceptance record activates
its freeze at the published version. Reserved crates do not promise future APIs.

## Version changes

Before 1.0, incompatible Rust API/semantic changes require a minor version change
and migration notes; patch releases preserve the documented API and behavior.
After an accepted 1.0 freeze, incompatible public Rust changes require a major
version; compatible additions use minor versions and compatible fixes use patch
versions. Pre-release identifiers denote incomplete release qualification and
carry no stable-release claim. The minimum supported compiler is part of the
release contract; raising it requires a minor release and an explicit note.

Review signatures, generic bounds, lifetimes, trait implementations/auto traits,
visibility and module paths, public struct fields, constructors, defaults,
exhaustive enum variants and documented side effects when evaluating compatibility.
Adding fields to externally constructible structs or variants to exhaustive enums
can break downstream code. Do not classify those as harmless additions.

## Enum extensibility rule

Owner decision 2026-12-08 (A2). This rule is normative for every public enum.

**Annotate `#[non_exhaustive]` when** the enum's variants represent an extensible
*model format, architecture, backend, or runtime capability*. Those domains grow
by design: new quantization formats, new architectures, new backends.

**Keep the enum exhaustive when** the domain is closed: a fixed wire vocabulary,
a fixed state set, or a bit-width/precision table whose members are defined by an
external specification and cannot be extended by this project.

**Every new public enum must document its classification** in a `///` comment:
either "extensible: annotated because <domain>" or "closed: exhaustive because
<reason>". A reviewer must be able to reject an enum that states neither.

Current inventory: 72 public enums, 29 classified extensible, 43 closed. The
29 extensible are frozen by the P0-3 split; the closed count grows only with
documented additions (P0-4's `ProfileKind` and `SidecarError`, P0-5B's
`HfNormalizer` and `HfPrependScheme`). No enum added since P0-3 is annotated, and
no pre-existing enum changed its classification.
Regenerate with `scripts/audit_public_enums.py`; do not hand-count.

### Why this is a breaking change, not a free hardening

`#[non_exhaustive]` is **not** backward compatible. Attaching it to an enum breaks
every existing exhaustive `match` on that enum, in this workspace and downstream.
It buys forward compatibility only. Therefore:

- The annotation must ship in a **major** version (3.0.0), together with the
  variant additions that motivated it. Splitting them pays the major bump twice.
- The annotation and the variant additions are one reviewed change, not two.
- Workspace crates are downstream crates for this purpose. `rci-runtime`
  matching on `rci-model`'s enums is a downstream consumer.

### Closed enums are still allowed to grow - expensively

An exhaustive enum that later needs a variant is a major change. The rule above
is a judgement about likelihood, not a promise that a "closed" enum can never
grow. If a closed enum must grow, record it as a breaking change; do not
retroactively reclassify it to avoid the version bump.

### Error enums are deliberately excluded

27 of the 66 public enums are error types. They grow often, but they are **not**
annotated in 3.0.0. Annotating them breaks every caller that matches errors
exhaustively while buying little (callers already carry a catch-all), and the
rule above names formats/architectures/backends/capabilities, not errors.

**Decided by the owner 2026-12-08:** all 27 error enums remain exhaustive and are
out of scope for 3.0.0. This is settled policy, not an open question. Reopening it
would be a policy change requiring its own review, not a scope addition to P0-3.

### Implemented: P0-3

The rule is applied, not only written. 29 enums carry `#[non_exhaustive]`; each
annotated enum has a classification comment. Compiler diagnostics determined the
wildcard repairs, and every repair fails closed (typed error or a named panic in
test-only reference code) rather than falling through. Proof that the attribute is
in force across the crate boundary, with the captured diagnostic, is
`scripts/verify_non_exhaustive.sh`.

## Intentional divergence: `QuantizationFormat`

`rci-tensor::QuantizationFormat` (`crates/rci-tensor/src/metadata.rs:4`) has only
`Q4_0` and `Q8_0`, while `rci-quant::QuantFormat` carries `Q4_0`, `Q8_0`, `F16`,
`BF16` and - from 3.0.0 - the K-quants. **This divergence is intentional and must
not be "fixed" by mirroring variants.**

`QuantizationFormat`'s companion `QuantizedBlockMetadata` is a documented
placeholder that can construct neither `TensorMetadata` nor a storage view
(`crates/rci-tensor/src/metadata.rs:9-10`), and the type has a single test use.
Adding variants to an inert type would create a second, unqualified source of
truth for supported formats. The qualified set lives in `rci-quant`.

When `rci-tensor` eventually gains real quantized storage views, its
`QuantizationFormat` must be reconciled with `QuantFormat` in a reviewed change -
as a deliberate widening, not as background consistency work.

The public error enums are structured matching interfaces. `Display` text is for
diagnostics and is not a machine-readable protocol; do not parse its wording.
Preserve documented error conditions, ownership return, failure atomicity and
retry/partial-progress behavior across compatible releases. Safety/correctness
fixes may reject previously accepted invalid inputs; record that explicitly.

## Numerical, memory and scheduling contracts

Compatibility promises documented operation-specific tolerances and semantics,
not identical floating-point bits across all CPUs or kernel changes unless an
operation explicitly guarantees exactness. Corrected arithmetic still requires
reference tests and a release note. Deterministic greedy tie-breaking, supported
tokenizer rules and stop-token inclusion are application-visible semantics.

Payload limits are scoped accounting contracts, not physical RSS ceilings or
allocation-free guarantees. Preserve which owners are charged, when reservations
release and which results survive pool shutdown. Report intentional changes to
capacity accounting. Worker count governs independent request execution; automatic
intra-operation parallelism, fairness deadlines or latency SLAs are not promised.
NUMA/affinity observations are startup snapshots, with explicitly documented OS
failure modes, not permanent residency guarantees.

## JSON and external assets

`docs/compatibility.json` has an explicit schema version independent of crate
versions. Consumers must check it. A breaking field/meaning change increments
that schema and supplies migration notes. Schema 2's `declared_context` migration
is documented in [the registry guide](COMPATIBILITY_REGISTRY.md#catalogue-schema-2-context-provenance).
An accepted checkpoint ID permanently identifies its exact bytes/hash and adapter
policy. A different conversion or incompatible adapter policy requires a **new
ID**, new numerical qualification and explicit migration notes; never retarget an
existing ID in a compatible release. New catalogue entries can be added without
silently widening the qualified scope of existing entries.

Benchmark and qualification JSON are evidence artifacts with their own schemas,
not a stable wire protocol for a serving API. Historical reports remain attached
to their measured Git/source/model/catalogue/tool identities. Never rewrite them
to imply a newer run. Model/tokenizer/reference data licensing is separate from
the repository license, and no SDK release relicenses those assets.

## Release review requirements

The [recorded candidate API review](API_REVIEW.md) and target-specific snapshots
cover all workspace libraries. CI rejects an unreviewed signature/inventory
change or retargeting/removal of an accepted checkpoint ID. This complements
semantic review; generated signatures alone cannot prove compatibility.

For each proposed release: record the exact commit and source fingerprint; compare
the public API to the last accepted version; list each incompatible change and
migration; compile integration examples/doctests; run both native CI and applicable
checkpoint/safety/fuzz/advisory gates; review performance investigations and every
inconclusive result relevant to a changed path; update support and known-limit
documentation; resolve licensing/packaging; then approve the freeze/tag/publication.
An API policy document, generated API HTML, clean compiler output or green test
run alone does not establish that these release gates are complete.
