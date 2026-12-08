# Rust dependency audit

Scope: audit section 3 (dependency health). Read from `Cargo.toml`/`Cargo.lock`,
2026-12-08. Read-only: no `cargo update`, no version change.

Toolchain floor: `edition = "2024"`, `rust-version = "1.85"` (`Cargo.toml:21-22`).

## 1. The dependency set is small

`Cargo.lock` holds 96 entries, most of them transitively pulled by dev tools
(`criterion`, `proptest`). Declared non-workspace dependencies across all crates:

| Crate | Version req | Used by | Role |
|---|---|---|---|
| `serde` | `1` (derive) | `rci-bench`, `rci-gguf`, `rci-hardware`, `rci-kernels` | metadata (de)serialization |
| `serde_json` | `1` | `rci-bench`, `rci-hardware` (+ dev) | reports |
| `sha2` | `0.10` | `rci-bench`, `rci-runtime` | checkpoint/report hashing |
| `memmap2` | `0.9` | `rci-memory` | memory-mapped weights |
| `criterion` | `=0.5.1` (dev) | `rci-bench` | benchmarks |
| `proptest` | `=1.6.0` (dev) | `rci-gguf` | property tests |
| `tempfile` | `3` (dev) | `rci-gguf` | test fixtures |

Locked: `criterion 0.5.1`, `proptest 1.6.0` - the exact-pin requests are honored.

**No unsafe-heavy, async, or C-linking dependency is declared.** The workspace
has no `tokio`, no `hyper`, no `bindgen`, no `cc`. That is consistent with the
transport-free design and makes the serving recommendation (a separate crate)
the only way HTTP could enter.

## 2. Maintained / redundant / unsafe

- **Maintained:** all six are widely used and current. `memmap2 0.9` is the
  current major line; `sha2 0.10` is the RustCrypto stable line.
- **Redundant:** none. `serde_json` depends on `serde`, which is already present -
  that is a shared transitive, not a duplicate declaration.
- **Deprecated:** none observed.
- **Unsafe surface:** concentrated in `memmap2` (mapping) and this project's own
  `unsafe` SIMD code, not in the metadata crates.

## 3. Feature-flag risk

`serde` is declared with `features = ["derive"]` in four crates; Cargo unifies
features across the build, so the derive macro is compiled once. No default-feature
disabling is used on runtime deps, so no crate relies on another's default-off.

`criterion` deliberately sets `default-features = false` with only
`cargo_bench_support` (`crates/rci-bench/Cargo.toml:32`), which avoids pulling
its plotting stack into the build.

## 4. Supply-chain and version-lock risk

| Risk | Assessment |
|---|---|
| Unpinned `version = "1"` / `"0.10"` | Real but bounded: `Cargo.lock` is committed, so builds are reproducible until someone runs `cargo update` |
| No `cargo audit` / `cargo deny` in the repo | Gap - advisories are not checked automatically |
| No vendor directory or checksum policy beyond `Cargo.lock` | Acceptable for a CPU-only library; the lockfile carries checksums |
| Python side | **Weaker**: qualification deps are prose only (`docs/W2_RESEARCH.md:24`), no lockfile - see `REFERENCE_PIN_AUDIT.md` §3 |

## 5. Recommended additions for V3

Only if V3 grows beyond the library:

1. `cargo deny` (or `cargo audit`) in CI - licenses and advisories.
2. A `requirements.txt`/lock for the qualification environment, so the Python
   pins become enforced rather than documented.
3. Keep the runtime dependency list at six; any new dependency for serving
   belongs in the separate service crate, not in `rci-runtime`.

## 6. UNVERIFIED

- No advisory scan was run (no `cargo audit` executed), so "no known
  vulnerabilities" is **not** claimed.
- License compatibility of every transitive crate was not enumerated here.
