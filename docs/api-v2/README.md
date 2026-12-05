# Reviewed v2 Rust API baseline

These are the 26 Linux-target snapshots generated from source commit
`89ecc3a29c1b9f5a36e06c22112cc0c31e648070` by the public API workflow run
`47516786073` in `jacxishipping/JXAI4`. Generation succeeded; comparison failed
because this new major-version baseline did not yet exist. The downloaded
artifact's source fingerprint and every snapshot hash were independently checked
before importing its exact bytes.

The pinned renderer is `cargo-public-api 0.44.2`, using
`nightly-2025-03-01`. Both `x86_64-unknown-linux-gnu` and
`aarch64-unknown-linux-gnu` are represented for all thirteen crates. The ARM API
was cross-generated on Linux; it does not certify native ARM execution.

`report.json` preserves the original generation provenance, not a claim that a
later release candidate was qualified. Future CI compares signatures to these
snapshots. Historical v1 snapshots and checkpoint identities in `docs/api` remain
unchanged. See `docs/API_V2_REVIEW.md` for the reviewed changes and limitations.
