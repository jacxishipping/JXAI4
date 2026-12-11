# Public Rust API review for the stable candidate

Review date: 2026-12-04. This is an author review of the implemented source API,
not an independent audit or release acceptance. The reviewed interface is
captured in [26 target/crate snapshots](api/manifest.json), generated with
`nightly-2025-03-01` Rustdoc JSON and `cargo-public-api 0.44.2`. Each target has
4,171 rendered lines. Both target interfaces are currently identical. The
manifest records raw JSON/snapshot hashes and the actual Rust source fingerprint;
it does not relabel earlier numerical or sanitizer reports as new runs.

## Review decisions

| Boundary | Decision and retained contract |
|---|---|
| Distribution | Release all thirteen crates together as the source SDK. `rci-runtime` is the application entry point; `rci-core` and `rci-scheduler` remain reserved empty boundaries. No claim of a published crates.io package or foreign ABI. |
| Paths and construction | Freeze existing public module paths, aliases, fields, constructors, trait bounds and exhaustive error/configuration variants. No cosmetic pre-release rename is necessary. New variants/fields on exhaustive externally constructible types require compatibility review and usually a major release. |
| Tensor ownership | `TensorElement` is sealed to supported primitive representations. Owned storage and checked metadata keep invariants private; mutable slices cannot change allocation length/shape. Views retain borrowing lifetimes and checked bounds/strides/alignment. The snapshot retains generic Send/Sync bounds. |
| Mapping and workspaces | `MappedFile::map` remains explicitly unsafe with a documented file-immutability safety obligation. Safe owned reads are available. Arena allocations are bounded, aligned disjoint slices; borrowed results cannot outlive their owners. This review does not make externally mutable mapped files safe. |
| Loading | Strict metadata, tensor-name/shape/format and budget checks remain mandatory. Exact checkpoint loading verifies complete bytes. A caller-supplied `Read + Seek` must represent the same immutable snapshot through verification/loading; the API does not authenticate a changing reader. The private `LoadedCheckpoint` pair prevents accidental mutation of the verified association. |
| Registry semantics | Freeze checkpoint ID → bytes, architecture, tensor formats, dimensions, tokenizer and adapter-policy identities. Different conversions/policies get new IDs. The [identity ledger](api/checkpoint-identities.json) checks existing IDs independently of report-link updates. Catalogue schema 2 is separate from crate semver; `declared_context` is not proof of training history. |
| Graph and decoder | Checked plans reject invalid lifetimes/shapes/bounds before execution. Incremental cache/session ownership is explicit. Single-step errors preserve the documented atomicity; chunked prefill can commit a prefix, and callers retry only the uncommitted suffix. Reset semantics, returned ownership and retained outputs are compatibility contracts. |
| Generation | Greedy selection checks the whole row for finite logits and breaks ties by lowest ID. The generated stop token is committed and returned. Context/token limits terminate explicitly. Token-ID generation does not imply chat templates, stochastic sampling or family-specific multi-EOG semantics. |
| Memory admission | Limits count documented logical/capacity payloads, not total RSS. Shared admission domains charge common retained owners once, retain identity pins, and release reservations across success/error/cancel/panic/drop. Independent domains are not a global process cap. Held execution results retain their charged memory. |
| Concurrency | Requests own their state. Pool shutdown/cancellation/error paths preserve documented ownership and reservations. Cancellation is cooperative at the documented boundaries. Worker count, closed-batch timings and batch formation do not promise fused batching, operation-level parallelism, fairness or a service SLA. |
| Placement | Affinity/NUMA observations describe verified startup state. A direct NUMA apply can leave changed policy if readback fails, as documented. Worker startup failure joins workers. Placement of future pages does not relocate already loaded weights; multi-node locality is not qualified. |
| Numeric kernels | Safe dispatch checks CPU and OS eligibility; SIMD internals remain isolated. Operation-specific error bounds, supported formats, fallback/rejection and finite-input rules govern compatibility. There is no universal bitwise cross-CPU guarantee or quantized activation equivalence to llama.cpp. |
| Tokenizers | Only the explicitly qualified original-Llama SPM and Qwen2 byte-BPE profiles are claimed. Bounded encoding/decoding and explicit special-token policy are preserved. Vocabulary data alone does not imply a compatible tokenizer; Mistral/Gemma paths are token IDs only. |
| Errors and serialization | Structured errors and documented failure conditions are APIs; diagnostic Display wording is not a protocol. Benchmark/qualification JSON has independent schemas and historical identities. Serde implementations present in public types are included in snapshots, but internal Rust layouts and benchmark JSON are not stable serving protocols. |

The interface review found no additional signature change needed before a stable
candidate. Earlier review corrected the misleading trained-context catalogue
field, and this review strengthens checkpoint-ID immutability. These are recorded
decisions, not evidence that every possible downstream application was tested.

The implementation and regression evidence behind these decisions is indexed in
[milestone acceptance](MILESTONE_ACCEPTANCE.md), [memory safety](MEMORY_SAFETY.md),
[shared admission](DECODER_POOL.md), [integration guide](INTEGRATION_GUIDE.md)
and the [support matrix](SUPPORT_MATRIX.md). Final stable freeze remains conditional
on exact release-candidate qualification and publication, as required by
[API policy](API_POLICY.md).

## Reproduce and review changes

```sh
rustup toolchain install nightly-2025-03-01 --profile minimal
rustup target add --toolchain nightly-2025-03-01 aarch64-unknown-linux-gnu
cargo +1.85.0 install cargo-public-api --version 0.44.2 --locked
python3 scripts/public_api_snapshot.py \
  --renderer "$HOME/.cargo/bin/cargo-public-api" \
  --output-directory target/new-api-review --check docs/api
```

Use a new output directory and unset sanitizer/custom Rust flags. Production
MSRV remains Rust 1.85; the nightly is only a pinned review-tool dependency.
The driver checks all workspace libraries with default features for both target
triples, retains build logs and JSON hashes, and compares the complete file set.
It omits only blanket implementations; **auto traits and derived implementations
remain**. Native execution is established by the separate hardware tests, not
these cross-target Rustdoc builds.

Any added/removed/changed API line fails the CI review gate; compatible additions
still need an intentional baseline update. Do not overwrite a baseline to hide a
breaking change. Archive the preceding release baseline, explain migration and
apply the version policy. Checkpoint IDs cannot be silently retargeted even if
the numerical tests pass. The tool does not prove semantic compatibility, inspect
function bodies/default values, evaluate every feature combination, guarantee
binary ABI, or replace review of documented side effects. Its output is tied to
the exact pinned compiler/renderer; tool upgrades require an isolated review.


## Stable freeze activation

Accepted `v1.0.0` publication at `bac79680ae7049f9cc230726d975fe25ef29f07e`
activates the reviewed Rust source API and semantic contracts. Exact-source CI
regenerated all 26 target/crate snapshots without a signature change, verified
the checkpoint identity ledger and published versioned API HTML. The release
qualification bundle and publication record retain the complete decisions and
limits. The initial snapshot manifest remains attributed to its original capture.


## W3 F16 addition (2026-12-08)

Intentional baseline update, reviewed line by line. The preceding baseline is
retained at `00c5ec4bc6eaf2de7a5d063b3209fd409ff5f886`; the files replaced were
`docs/api-v2/{x86_64,aarch64}-unknown-linux-gnu/rci-quant.txt`
(sha256 `4675184bac226968bf282d87b919b30badabf011fd91e82734ad84516b3a41b7`,
identical on both targets) and `docs/api-v2/report.json`
(sha256 `93401df7db1c1c2d77e4b6aac3d739d910cd4dd48edd8b29c5d5d649c6074ae6`).

The complete reviewed diff, identical on both target triples:

| Change | Kind |
|---|---|
| `pub rci_quant::QuantFormat::F16` | **added enum variant** |
| `pub const fn QuantFormat::is_scalar_float(self) -> bool` | added inherent method |
| `pub const fn QuantFormat::short_name(self) -> &'static str` | added inherent method |

No signature, field, trait implementation or module path was removed or changed,
and no other crate's snapshot moved.

### This is not a purely compatible addition

`QuantFormat` is exhaustive and externally constructible, so a new variant is
breaking for downstream code even though the diff contains no removals. This is
demonstrated rather than asserted: three in-workspace fixture matches
(`tests/llama_loader.rs`, `tests/quantized_decoder.rs`, `tests/qwen2_loader.rs`)
failed to compile with `E0004: non-exhaustive patterns` until each gained an
`F16` arm. `API_POLICY.md` classifies this case as "usually a major release".

Consequences recorded here rather than decided:

- At release time the reviewed diff contains a breaking change, so the version
  policy points at a major release for the combined V3 work, or F16 is reverted,
  or the enum gains `#[non_exhaustive]` in a separately reviewed change that would
  itself be breaking once more. No version number is changed by this entry.
- The migration note for downstream users is one line: add a `QuantFormat::F16`
  arm, which for a decode-dispatch `match` means routing it through the
  already-public `half_to_f32` rather than a block decoder.
- `decode_block` continues to reject scalar-float formats; F16 and BF16 are
  per-element decoders, which is why they take `Fallback::StorageFormat` and are
  reported as `scalar.f16.gemm` rather than a gathered-block kernel.

## K-quant super-block decoders (2026-12-08)

Intentional baseline update, reviewed line by line. The preceding baseline is the
one committed with F16 (`98aeb21`); only `rci-quant`'s snapshot moved, and the new
file is byte-identical on both target triples.

The reviewed diff is six additive lines:

| Change | Kind |
|---|---|
| `pub mod rci_quant::kquant` | added public module |
| `pub const kquant::SUPER_BLOCK_ELEMENTS: usize` | added constant |
| `pub const kquant::Q4_K_BLOCK_BYTES: usize` | added constant |
| `pub const kquant::Q6_K_BLOCK_BYTES: usize` | added constant |
| `pub fn kquant::decode_q4_k(block: &[u8], out: &mut [f32; 256])` | added function |
| `pub fn kquant::decode_q6_k(block: &[u8], out: &mut [f32; 256])` | added function |

No existing signature, field, variant, trait implementation or module path was
removed or changed.

### Why this one is genuinely compatible, unlike F16

This is the distinction worth keeping straight. Adding a `QuantFormat` variant
breaks downstream exhaustive matches even with no removals; adding a *module* does
not, because no downstream match can be exhaustive over a module namespace. So this
entry needs a baseline update but carries no version consequence, and the version
question stays open solely on the F16 variant.

The design choice was deliberate: K-quant decoding was kept out of `QuantFormat`
precisely so the still-unresolved F16 decision did not get compounded, and so
loader wiring can decide its own format story later.

### Contract of the new functions

Both take a borrow of exactly one super-block and write exactly 256 values. They
panic on a wrong-length slice and do not return `Result`: the length is a
compile-time constant of the format, so a caller that cannot supply one block has
a bug rather than a runtime condition. No allocation, no SIMD, no threads, no
assertion about performance.

The `out: &mut [f32; 256]` type is load-bearing: it makes a short output buffer
unrepresentable instead of a checked error.

## Baseline staleness found during P0-9 (2026-12-08)

The 26 snapshots referenced above do not match the source they claim to describe.
This was found while attempting the P0-9 regeneration and is recorded here rather
than fixed by regenerating, because the required renderer cannot be built on this
host.

**Method.** `cargo-public-api 0.44.2` fails to install offline: its `curl`
dependency builds vendored `curl-sys`, which compiles against system OpenSSL, and
this host has OpenSSL 4.0.3 while the pinned `openssl-sys 0.9.88` supports at most
3.x. The rendering step has no such dependency, so a local renderer was built
against the cached `public-api 0.44.2` library implementing the same call the CLI
uses (`Builder::from_rustdoc_json`, `omit_blanket_impls`, `writeln!("{item}")`;
`cargo-public-api-0.44.2/src/plain.rs:77-83`). Fidelity was verified rather than
assumed: it emits `Copy` for `DecoderConfig`, which derives it, and omits it for
`QuantizedReport`, which derives only `Debug, Clone`.

**Finding.** The committed `rci-runtime.txt` records `Copy`,
`PartialEq` and `StructuralPartialEq` for
`rci_runtime::decoder::QuantizedReport`
(`docs/api/x86_64-unknown-linux-gnu/rci-runtime.txt:427,431`). That struct has
derived only `Debug, Clone` since `89ecc3a`, the commit that introduced both the
struct and the snapshot (`crates/rci-runtime/src/decoder.rs:523`). A renderer
cannot produce those impls from this source, so the baseline is wrong here
regardless of renderer.

After normalising the `#[non_exhaustive]` prefixes that P0-3 added, every crate
matches the faithful render except this one struct, on both targets. The
remaining differences are the expected P0 content: the new annotations, and
`TensorType::Q4_K`/`Q6_K` from P0-6.

**Not done deliberately.** No snapshot was regenerated. The manifest records
`cargo-public-api 0.44.2` as the renderer; producing files with a different
renderer while keeping that claim would falsify provenance, which is worse than a
known-stale baseline. Regeneration should happen on a host where the pinned CLI
builds, and should be a single reviewed commit. The `QuantizedReport` line
mismatch means that commit will not be a pure addition.

## Baseline regenerated (2026-12-11)

The staleness above is resolved by regeneration, not by editing the baseline.
The pinned renderer now builds on this host (`openssl-sys 0.9.88` needs OpenSSL
1.x headers; installing `libssl-dev`/`pkg-config` was the missing piece), so
`docs/api-v3` was produced by the documented procedure:

- `cargo-public-api 0.44.2`, `nightly-2025-03-01`, both `x86_64-unknown-linux-gnu`
  and `aarch64-unknown-linux-gnu`, via `scripts/public_api_snapshot.py`.
- `report.json` records the exact toolchain, renderer and
  `rust_source_sha256 869a0e15...4877d7c`.

Reason: the tokenizer pipeline work (P0-5B) added public items
(`HfPipeline`, `HfNormalizer`, `HfPrependScheme`) and the runtime loader's
`HfLoadError` gained a variant. The changes are additions plus one documented
enum variant, and the regenerated baseline shows them explicitly instead of
hiding them.

Old aggregate of the 26 `*.txt` files: `6a30823f...924d6`.
New aggregate: `8effac1c...6cfe8`.

The `QuantizedReport` line mismatch noted above disappears in the regenerated
baseline - it was a baseline error, as diagnosed, not a renderer difference.
