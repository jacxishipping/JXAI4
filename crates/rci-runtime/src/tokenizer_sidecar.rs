//! Tokenizer sidecar asset plumbing. This module resolves and verifies a
//! declared sidecar; it does **not** interpret the file. Interpreting
//! `tokenizer.json` is P0-5's job.
//!
//! Two rules are load-bearing and enforced here rather than left to callers:
//!
//! 1. **Presence never selects a profile.** A sidecar on disk does not imply the
//!    HF profile is in effect, and an absent sidecar does not downgrade a
//!    declared HF profile to SentencePiece. Callers pass the profile they were
//!    told to use; this module validates that profile against the assets.
//! 2. **No silent fallback.** If a sidecar is declared but missing, unreadable,
//!    the wrong length, or hash-mismatched, that is a named error. Substituting
//!    another tokenizer would produce plausible token ids that are silently
//!    wrong, which is worse than refusing to load.
//!
//! P0-4 deliberately contains no knowledge of which *new* profiles exist. The
//! question "does this profile read a sidecar" is answered by
//! [`ProfileKind`], which callers supply. That keeps this task revertible and
//! lets P0-5 add the HF profile without editing this file's verification logic.
use rci_model::compatibility::{SidecarAsset, TokenizerProfile};
use sha2::{Digest, Sha256};
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;

/// What a caller knows about the selected tokenizer profile's asset needs.
///
/// This exists instead of matching on `TokenizerProfile` directly so P0-4 does
/// not encode P0-5's vocabulary. Adding the HF profile changes the caller, not
/// the verification path below.
///
/// Closed: exhaustive because there are exactly two answers to "does this
/// profile read a sidecar asset", and both are handled. A third answer would be
/// a different design, not a new variant.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ProfileKind {
    /// The profile reads only GGUF metadata; a declared sidecar is inert.
    GgufOnly,
    /// The profile requires a sidecar asset and cannot run without one.
    RequiresSidecar,
}

/// Why a sidecar was rejected. Each variant names the specific failure so a
/// caller can report an actionable reason instead of "tokenizer failed".
///
/// Closed: exhaustive because these are the complete failure modes of verifying
/// a declared asset, and callers are expected to match them to report the
/// reason. Error enums are deliberately not `#[non_exhaustive]` in this project
/// (see `docs/API_POLICY.md`).
#[derive(Debug)]
pub enum SidecarError {
    /// The selected profile requires a sidecar, but the checkpoint declares none.
    NotDeclared,
    /// A sidecar was declared but the file is not present at the given path.
    Missing { path: String },
    /// The file exists but could not be opened, read or hashed.
    Unreadable { path: String, reason: String },
    /// The observed byte length differs from the recorded asset length.
    LengthMismatch { expected: u64, actual: u64 },
    /// The SHA-256 differs from the recorded asset digest.
    DigestMismatch {
        expected: &'static str,
        actual: String,
    },
}
impl std::fmt::Display for SidecarError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::NotDeclared => write!(
                f,
                "selected tokenizer profile requires a sidecar asset, but the \
                 checkpoint declares none"
            ),
            Self::Missing { path } => write!(f, "declared tokenizer sidecar is missing: {path}"),
            Self::Unreadable { path, reason } => {
                write!(
                    f,
                    "declared tokenizer sidecar is unreadable: {path}: {reason}"
                )
            }
            Self::LengthMismatch { expected, actual } => write!(
                f,
                "tokenizer sidecar length mismatch: expected {expected}, observed {actual}"
            ),
            Self::DigestMismatch { expected, actual } => write!(
                f,
                "tokenizer sidecar SHA-256 mismatch: expected {expected}, observed {actual}"
            ),
        }
    }
}
impl std::error::Error for SidecarError {}

/// A verified sidecar. Holding one means the bytes at `path` matched the
/// declared digest and length at verification time; it does not mean the file
/// is a usable tokenizer, which only P0-5 can determine.
#[derive(Debug)]
pub struct VerifiedSidecar {
    path: String,
    sha256: String,
    byte_len: u64,
}
impl VerifiedSidecar {
    pub fn path(&self) -> &str {
        &self.path
    }
    pub fn sha256(&self) -> &str {
        &self.sha256
    }
    pub fn byte_len(&self) -> u64 {
        self.byte_len
    }
}

/// Map a declared tokenizer profile to its asset requirement.
///
/// This is the single place that decides which profiles read a sidecar.
///
/// `TokenizerProfile` is `#[non_exhaustive]`, so a wildcard arm is unavoidable in
/// this crate. Rather than default a new variant to [`ProfileKind::GgufOnly`]
/// (which would silently select a tokenizer that ignores a declared sidecar), the
/// unknown arm panics with a name. A load that cannot classify its own profile is
/// a programming error, and failing loudly is the only behaviour that cannot
/// produce plausibly-wrong ids. This mirrors the existing idiom in
/// `rci-model/examples/support/catalogue_json.rs`.
pub fn profile_kind(profile: TokenizerProfile) -> ProfileKind {
    match profile {
        TokenizerProfile::LlamaSpm | TokenizerProfile::Qwen2Bpe => ProfileKind::GgufOnly,
        TokenizerProfile::HfSidecar => ProfileKind::RequiresSidecar,
        other => panic!(
            "tokenizer_sidecar: unrecognised TokenizerProfile {other:?}; \
             refusing to guess its sidecar requirement"
        ),
    }
}

/// Resolve a declared sidecar for the selected profile kind.
///
/// - [`ProfileKind::GgufOnly`] returns `Ok(None)` **even when a sidecar is
///   declared**. The declaration is inert metadata for that profile, which is
///   what makes "sidecar present, profile says llama_spm" run as llama_spm and
///   leave the file untouched.
/// - [`ProfileKind::RequiresSidecar`] fails with [`SidecarError::NotDeclared`]
///   when no asset is declared, and otherwise verifies it.
pub fn resolve(
    kind: ProfileKind,
    declared: Option<SidecarAsset>,
    path: &Path,
) -> Result<Option<VerifiedSidecar>, SidecarError> {
    if kind == ProfileKind::GgufOnly {
        // An unused asset must not be able to fail a load.
        return Ok(None);
    }
    let asset = declared.ok_or(SidecarError::NotDeclared)?;
    verify(asset, path).map(Some)
}

/// Verify a declared sidecar without consulting the profile.
///
/// Used by the identity gate, which must detect a swapped sidecar regardless of
/// which profile a caller later selects.
pub fn verify(asset: SidecarAsset, path: &Path) -> Result<VerifiedSidecar, SidecarError> {
    let display = path.display().to_string();
    if !path.exists() {
        return Err(SidecarError::Missing { path: display });
    }
    let mut file = std::fs::File::open(path).map_err(|e| SidecarError::Unreadable {
        path: display.clone(),
        reason: e.to_string(),
    })?;
    let actual_len = file
        .seek(SeekFrom::End(0))
        .map_err(|e| SidecarError::Unreadable {
            path: display.clone(),
            reason: e.to_string(),
        })?;
    if actual_len != asset.byte_len() {
        return Err(SidecarError::LengthMismatch {
            expected: asset.byte_len(),
            actual: actual_len,
        });
    }
    file.seek(SeekFrom::Start(0))
        .map_err(|e| SidecarError::Unreadable {
            path: display.clone(),
            reason: e.to_string(),
        })?;
    // Bounded pass: never hash an unbounded growing stream, matching the
    // checkpoint identity check's contract.
    let mut remaining = actual_len;
    let mut digest = Sha256::new();
    let mut buffer = [0u8; 8192];
    while remaining != 0 {
        let len = remaining.min(buffer.len() as u64) as usize;
        file.read_exact(&mut buffer[..len])
            .map_err(|e| SidecarError::Unreadable {
                path: display.clone(),
                reason: e.to_string(),
            })?;
        digest.update(&buffer[..len]);
        remaining -= len as u64;
    }
    let after = file
        .seek(SeekFrom::End(0))
        .map_err(|e| SidecarError::Unreadable {
            path: display.clone(),
            reason: e.to_string(),
        })?;
    if after != actual_len {
        return Err(SidecarError::LengthMismatch {
            expected: actual_len,
            actual: after,
        });
    }
    let actual = format!("{:x}", digest.finalize());
    if actual != asset.sha256() {
        return Err(SidecarError::DigestMismatch {
            expected: asset.sha256(),
            actual,
        });
    }
    Ok(VerifiedSidecar {
        path: display,
        sha256: actual,
        byte_len: actual_len,
    })
}
