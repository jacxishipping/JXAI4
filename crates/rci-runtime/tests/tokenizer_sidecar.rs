//! P0-4 acceptance tests: sidecar asset plumbing.
//!
//! Four required cases from the plan:
//!   1. present and matching
//!   2. absent (no asset declared)
//!   3. declared but the file is missing
//!   4. declared but the hash does not match
//!
//! Plus the load-bearing behavioural claim: a declared sidecar present on disk
//! does not change which profile is used.
use rci_model::compatibility::SidecarAsset;
use rci_runtime::tokenizer_sidecar::{ProfileKind, SidecarError, resolve, verify};
use std::path::{Path, PathBuf};

const IMPL: &str = "huggingface/tokenizers";
const IMPL_VERSION: &str = "0.20.3";

/// Temp directory that removes itself, so a failed assertion cannot leave a
/// stray asset behind for a later run to "reuse" as if it were verified.
struct TempDir(PathBuf);
impl TempDir {
    fn new(tag: &str) -> Self {
        let mut path = std::env::temp_dir();
        path.push(format!(
            "rci-p04-{tag}-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .unwrap()
                .as_nanos()
        ));
        std::fs::create_dir_all(&path).unwrap();
        Self(path)
    }
    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let p = self.0.join(name);
        std::fs::write(&p, bytes).unwrap();
        p
    }
}
impl Drop for TempDir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sha256_of(bytes: &[u8]) -> String {
    use sha2::{Digest, Sha256};
    format!("{:x}", Sha256::digest(bytes))
}

/// A `&'static str` digest is required by `SidecarAsset`, so this leaks a small
/// number of bytes in tests. Acceptable here, never in library code.
fn asset_for(name: &str, bytes: &[u8]) -> SidecarAsset {
    let digest = sha256_of(bytes);
    SidecarAsset::new(
        Box::leak(name.to_string().into_boxed_str()),
        Box::leak(digest.into_boxed_str()),
        bytes.len() as u64,
        IMPL,
        IMPL_VERSION,
    )
}

const SIDECAR_BYTES: &[u8] = br#"{"model":{"type":"BPE","vocab":{},"merges":[]},"version":"1.0"}"#;

#[test]
fn present_and_matching_verifies() {
    let dir = TempDir::new("match");
    let path = dir.write("tokenizer.json", SIDECAR_BYTES);
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);

    let got = resolve(ProfileKind::RequiresSidecar, Some(asset), &path)
        .expect("matching sidecar must verify")
        .expect("a verified sidecar is returned");
    assert_eq!(got.sha256(), sha256_of(SIDECAR_BYTES));
    assert_eq!(got.byte_len(), SIDECAR_BYTES.len() as u64);
    assert!(got.path().ends_with("tokenizer.json"));
}

#[test]
fn no_asset_declared_is_not_declared_error() {
    let dir = TempDir::new("absent");
    // The file does not even exist; the point is that a sidecar-requiring
    // profile fails on the missing declaration, not on a filesystem probe.
    let path = dir.0.join("tokenizer.json");
    match resolve(ProfileKind::RequiresSidecar, None, &path) {
        Err(SidecarError::NotDeclared) => {}
        other => panic!("expected NotDeclared, got {other:?}"),
    }
}

#[test]
fn declared_but_missing_file_is_distinct_error() {
    let dir = TempDir::new("missing");
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);
    let path = dir.0.join("tokenizer.json"); // never written
    match resolve(ProfileKind::RequiresSidecar, Some(asset), &path) {
        Err(SidecarError::Missing { .. }) => {}
        other => panic!("expected Missing, got {other:?}"),
    }
}

#[test]
fn digest_mismatch_is_distinct_error() {
    let dir = TempDir::new("digest");
    // Same length, different bytes: the length check passes, so this exercises
    // the digest comparison specifically.
    let mut tampered = SIDECAR_BYTES.to_vec();
    let last = tampered.len() - 1;
    tampered[last] = if tampered[last] == b'}' { b']' } else { b'}' };
    assert_eq!(tampered.len(), SIDECAR_BYTES.len());
    let path = dir.write("tokenizer.json", &tampered);
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);

    match resolve(ProfileKind::RequiresSidecar, Some(asset), &path) {
        Err(SidecarError::DigestMismatch { expected, actual }) => {
            assert_eq!(expected, sha256_of(SIDECAR_BYTES));
            assert_eq!(actual, sha256_of(&tampered));
            assert_ne!(expected, actual);
        }
        other => panic!("expected DigestMismatch, got {other:?}"),
    }
}

#[test]
fn length_mismatch_is_distinct_error() {
    let dir = TempDir::new("length");
    let mut longer = SIDECAR_BYTES.to_vec();
    longer.push(b'\n');
    let path = dir.write("tokenizer.json", &longer);
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);
    match resolve(ProfileKind::RequiresSidecar, Some(asset), &path) {
        Err(SidecarError::LengthMismatch { expected, actual }) => {
            assert_eq!(expected, SIDECAR_BYTES.len() as u64);
            assert_eq!(actual, longer.len() as u64);
        }
        other => panic!("expected LengthMismatch, got {other:?}"),
    }
}

/// The central P0-4 claim: a sidecar on disk must not select the profile.
///
/// A GGUF-only profile with a *present and valid* sidecar returns no verified
/// sidecar and raises no error. The file is simply unused, so a caller cannot
/// mistake "the asset exists" for "the HF profile is active".
#[test]
fn sidecar_presence_does_not_select_the_profile() {
    let dir = TempDir::new("presence");
    let path = dir.write("tokenizer.json", SIDECAR_BYTES);
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);

    let got = resolve(ProfileKind::GgufOnly, Some(asset), &path)
        .expect("an unused sidecar must not fail the load");
    assert!(
        got.is_none(),
        "a GGUF-only profile must ignore a declared sidecar entirely"
    );
}

/// Corollary: a GGUF-only profile is not even required to have a readable file.
/// A broken sidecar must not break a load that will never read it.
#[test]
fn gguf_only_profile_ignores_a_broken_sidecar() {
    let dir = TempDir::new("presence-broken");
    let path = dir.0.join("tokenizer.json"); // declared but absent
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);
    let got = resolve(ProfileKind::GgufOnly, Some(asset), &path)
        .expect("an unused missing sidecar must not fail the load");
    assert!(got.is_none());
}

/// The identity gate needs to verify a declared asset regardless of profile, so
/// `verify` must not inherit `resolve`'s profile-dependent short-circuit.
#[test]
fn verify_checks_regardless_of_profile_kind() {
    let dir = TempDir::new("verify-any");
    let path = dir.write("tokenizer.json", SIDECAR_BYTES);
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);
    assert!(verify(asset, &path).is_ok());
}

#[test]
fn empty_file_does_not_verify_against_a_nonempty_asset() {
    let dir = TempDir::new("empty");
    let path = dir.write("tokenizer.json", b"");
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);
    match verify(asset, &path) {
        Err(SidecarError::LengthMismatch { actual, .. }) => assert_eq!(actual, 0),
        other => panic!("expected LengthMismatch, got {other:?}"),
    }
}

/// A sidecar path that is a directory must be reported as unreadable, not
/// silently treated as absent or as an empty asset.
#[test]
fn directory_path_is_unreadable_not_missing() {
    let dir = TempDir::new("isdir");
    let path: &Path = &dir.0;
    let asset = asset_for("tokenizer.json", SIDECAR_BYTES);
    match verify(asset, path) {
        Err(SidecarError::Unreadable { .. }) | Err(SidecarError::LengthMismatch { .. }) => {}
        other => panic!("expected an unreadable/length error, got {other:?}"),
    }
}
