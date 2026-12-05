# V2 public API review

Reviewed on December 5, 2026 against the immutable v1 snapshots. The reviewed
Linux-generated source fingerprint is
`8af7679ef1be1d2e771a68be35b3c553cb3c86150b31b92883c9e588ddedd395`.
Generation provenance and all original hashes are retained in `docs/api-v2`.

## Signature review

The same five crates change on both targets; the other eight retain their v1
public signatures. Existing `Send`/`Sync` contracts remain represented.

- `rci-kernels` adds typed quantized requests, selection/fallback diagnostics,
  cancellable registry dispatch, and requested/effective thread report fields.
- `rci-quant` adds validated single-block decoding without replacing its scalar
  reference operations or retained-format matrix API.
- `rci-runtime` reexports compute configuration/context/policy/error types and
  adds explicit logits modes, configurable prefill, cancellation variants,
  compute-context attachment and reusable-storage diagnostics.
- `rci-scheduler` adds the bounded shared compute context, row executor,
  configuration, policy, errors and execution statistics.
- `rci-tensor` adds owning zero-copy shape conversion.

The intentional major-version breaks are additional public report fields and
decoder-error variants, and removal of aggregate `QuantizedReport`'s `Copy`,
`PartialEq` and `Eq` implementations because its diagnostics now own a vector.
Consumers should borrow reports or explicitly clone them, compare relevant
fields rather than whole reports, update report literals and handle the new
error variants. Existing low-level all-row step/prefill entry points remain.
The integration, defaults and memory-accounting migration is in `docs/V2.md`.

## Acceptance limits

The 26 snapshots are accepted as the reviewed v2 source-signature baseline, not
as native model, thread-safety or performance acceptance. Runtime guarantees
still require the exact-candidate tests and release evidence. Cross-generated
ARM signatures do not replace an ARM machine. Default-feature Rust source API
coverage does not make benchmark JSON a stable v1 schema or certify undocumented
semantic compatibility. All seven historical checkpoint identities are retained
byte-for-byte; new Qwen identities remain unqualified until their separate gates
pass. No tolerance, numerical limit or release performance criterion is relaxed.
