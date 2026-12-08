//! Load a declared HF `tokenizer.json` sidecar into a [`HfBpeTokenizer`].
//!
//! This is the P0-5A interpretation layer. It is deliberately strict: it accepts
//! exactly the shapes it can reproduce faithfully and returns a named error for
//! everything else. A lenient parser that ignored an unknown `pre_tokenizer` or
//! `normalizer` would emit plausible token ids that are silently wrong, which is
//! the failure mode this project refuses.
//!
//! Two rules from P0-4 remain in force and are not re-litigated here:
//!
//! 1. Presence of this file never selects the profile. The caller passes the
//!    profile; this module only reads a sidecar that was already declared and
//!    verified.
//! 2. No silent fallback. A malformed sidecar is an error, never a downgrade.
use crate::tokenizer_sidecar::{SidecarError, VerifiedSidecar};
use rci_tokenizer::{HfBpeLimits, HfBpeTokenizer, HfToken, HfTokenKind, SpecialTokens, TokenId};
use serde_json::Value;
use std::path::Path;

/// Why a `tokenizer.json` could not be loaded.
///
/// Closed: exhaustiveness is required so callers report the reason rather than a
/// generic failure. Error enums stay exhaustive in this project
/// (`docs/API_POLICY.md`).
#[derive(Debug)]
pub enum HfLoadError {
    /// The file could not be read.
    Read { path: String, reason: String },
    /// The bytes are not valid JSON or not a JSON object.
    Malformed { reason: String },
    /// A required section is absent.
    Missing { section: &'static str },
    /// The model type is not `BPE`.
    UnsupportedModel { found: String },
    /// The pre-tokenizer is not a supported `Metaspace`.
    UnsupportedPreTokenizer { found: String },
    /// A normalizer was declared; none is implemented.
    UnsupportedNormalizer { found: String },
    /// The post-processor was not the supported `None` or a template this loader
    /// refuses to evaluate.
    UnsupportedPostProcessor { found: String },
    /// The vocabulary is structurally invalid.
    InvalidVocabulary { reason: String },
    /// The tokenizer engine rejected the assembled vocabulary.
    Engine { reason: String },
    /// The verified sidecar was not the file this loader expects.
    Sidecar { reason: String },
}
impl std::fmt::Display for HfLoadError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Read { path, reason } => write!(f, "cannot read tokenizer sidecar {path}: {reason}"),
            Self::Malformed { reason } => write!(f, "tokenizer sidecar is malformed: {reason}"),
            Self::Missing { section } => write!(f, "tokenizer sidecar has no {section}"),
            Self::UnsupportedModel { found } => write!(f, "unsupported tokenizer model type {found}, only BPE is implemented"),
            Self::UnsupportedPreTokenizer { found } => write!(f, "unsupported pre-tokenizer {found}, only Metaspace is implemented"),
            Self::UnsupportedNormalizer { found } => write!(f, "unsupported normalizer {found}, none is implemented"),
            Self::UnsupportedPostProcessor { found } => write!(f, "unsupported post-processor {found}"),
            Self::InvalidVocabulary { reason } => write!(f, "invalid tokenizer vocabulary: {reason}"),
            Self::Engine { reason } => write!(f, "tokenizer engine rejected the vocabulary: {reason}"),
            Self::Sidecar { reason } => write!(f, "sidecar verification failed: {reason}"),
        }
    }
}
impl std::error::Error for HfLoadError {}
impl From<SidecarError> for HfLoadError {
    fn from(error: SidecarError) -> Self {
        Self::Sidecar {
            reason: error.to_string(),
        }
    }
}

/// A loaded, validated HF tokenizer plus the facts needed to report provenance.
#[derive(Debug)]
pub struct LoadedHfTokenizer {
    pub tokenizer: HfBpeTokenizer,
    pub pre_tokenizer: &'static str,
    pub tokenizer_json_sha256: String,
}

fn object<'a>(value: &'a Value, section: &'static str) -> Result<&'a Value, HfLoadError> {
    if value.is_null() {
        return Err(HfLoadError::Missing { section });
    }
    Ok(value)
}

/// Reject any pre-tokenizer that is not the supported Metaspace configuration.
fn check_pre_tokenizer(value: &Value) -> Result<&'static str, HfLoadError> {
    if value.is_null() {
        return Err(HfLoadError::UnsupportedPreTokenizer {
            found: "None".into(),
        });
    }
    let kind = value
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| HfLoadError::Malformed {
            reason: "pre_tokenizer has no string type".into(),
        })?;
    if kind != "Metaspace" {
        // A Sequence (e.g. ByteLevel then Metaspace) also lands here: it must be
        // implemented explicitly, not approximated by the first element.
        return Err(HfLoadError::UnsupportedPreTokenizer {
            found: kind.into(),
        });
    }
    let replacement = value
        .get("replacement")
        .and_then(Value::as_str)
        .unwrap_or("\u{2581}");
    if replacement != "\u{2581}" {
        return Err(HfLoadError::UnsupportedPreTokenizer {
            found: format!("Metaspace with replacement {replacement:?}"),
        });
    }
    // `split=true` and `prepend_scheme="always"` are what this engine implements.
    // A different scheme is a different algorithm.
    let scheme = value
        .get("prepend_scheme")
        .and_then(Value::as_str)
        .unwrap_or("always");
    if scheme != "always" {
        return Err(HfLoadError::UnsupportedPreTokenizer {
            found: format!("Metaspace with prepend_scheme {scheme:?}"),
        });
    }
    let split = value.get("split").and_then(Value::as_bool).unwrap_or(true);
    if !split {
        return Err(HfLoadError::UnsupportedPreTokenizer {
            found: "Metaspace with split=false".into(),
        });
    }
    Ok("Metaspace")
}

/// Parse `tokenizer.json` text into a validated tokenizer.
///
/// `sha256` is recorded on the result for provenance and must describe `text`.
pub fn parse(
    text: &str,
    sha256: String,
    limits: HfBpeLimits,
) -> Result<LoadedHfTokenizer, HfLoadError> {
    let document: Value = serde_json::from_str(text).map_err(|e| HfLoadError::Malformed {
        reason: e.to_string(),
    })?;
    if !document.is_object() {
        return Err(HfLoadError::Malformed {
            reason: "top level is not an object".into(),
        });
    }

    let model = object(&document, "model")?.get("model").ok_or(HfLoadError::Missing {
        section: "model",
    })?;
    let model_type = model
        .get("type")
        .and_then(Value::as_str)
        .ok_or_else(|| HfLoadError::Malformed {
            reason: "model has no string type".into(),
        })?;
    if model_type != "BPE" {
        return Err(HfLoadError::UnsupportedModel {
            found: model_type.into(),
        });
    }

    let pre_tokenizer = check_pre_tokenizer(
        document
            .get("pre_tokenizer")
            .ok_or(HfLoadError::Missing {
                section: "pre_tokenizer",
            })?,
    )?;

    if let Some(normalizer) = document.get("normalizer") {
        if !normalizer.is_null() {
            let found = normalizer
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            return Err(HfLoadError::UnsupportedNormalizer { found });
        }
    }
    if let Some(post) = document.get("post_processor") {
        if !post.is_null() {
            let found = post
                .get("type")
                .and_then(Value::as_str)
                .unwrap_or("unknown")
                .to_string();
            // A template processor would add special tokens itself; honouring BOS
            // is the caller's option, so evaluating a template here would double
            // the markers. Refuse rather than guess.
            return Err(HfLoadError::UnsupportedPostProcessor { found });
        }
    }

    let vocab = model
        .get("vocab")
        .and_then(Value::as_object)
        .ok_or_else(|| HfLoadError::InvalidVocabulary {
            reason: "model.vocab is not an object".into(),
        })?;

    // Dense id space: every id below the maximum must be populated, or decoding an
    // id would read a hole.
    let mut max_id = 0usize;
    for id in vocab.values() {
        let id = id.as_u64().ok_or_else(|| HfLoadError::InvalidVocabulary {
            reason: "vocab id is not an unsigned integer".into(),
        })? as usize;
        max_id = max_id.max(id);
    }
    if vocab.len() != max_id + 1 {
        return Err(HfLoadError::InvalidVocabulary {
            reason: "vocab ids are not a dense 0..n range".into(),
        });
    }
    if vocab.len() > limits.max_vocabulary {
        return Err(HfLoadError::InvalidVocabulary {
            reason: "vocabulary exceeds the configured limit".into(),
        });
    }

    let unknown_piece = model.get("unk_token").and_then(Value::as_str);
    let mut pieces: Vec<Option<(String, HfTokenKind)>> = vec![None; vocab.len()];
    for (piece, id) in vocab {
        let id = id.as_u64().expect("checked above") as usize;
        if pieces[id].is_some() {
            return Err(HfLoadError::InvalidVocabulary {
                reason: format!("duplicate id {id}"),
            });
        }
        let kind = match unknown_piece {
            Some(unk) if piece == unk => HfTokenKind::Unknown,
            _ => HfTokenKind::Normal,
        };
        pieces[id] = Some((piece.clone(), kind));
    }

    let mut specials = SpecialTokens {
        bos: None,
        eos: None,
        unknown: None,
    };
    if let Some(unk) = unknown_piece {
        specials.unknown = pieces
            .iter()
            .position(|p| matches!(p, Some((piece, _)) if piece == unk))
            .map(|id| TokenId(id as u32));
    }
    // added_tokens carry explicit special roles; classify them so they are never
    // produced by merges and are skippable on decode.
    if let Some(added) = document.get("added_tokens").and_then(Value::as_array) {
        for token in added {
            let Some(content) = token.get("content").and_then(Value::as_str) else {
                continue;
            };
            let Some(id) = token.get("id").and_then(Value::as_u64) else {
                continue;
            };
            let id = id as usize;
            if id >= pieces.len() {
                return Err(HfLoadError::InvalidVocabulary {
                    reason: format!("added token id {id} is outside the vocabulary"),
                });
            }
            let special = token.get("special").and_then(Value::as_bool).unwrap_or(false);
            if !special {
                continue;
            }
            // `<unk>` is listed in added_tokens as special too. Reclassifying it
            // as Control would erase its unknown role and make unencodable text a
            // hard error instead of mapping to unk, so preserve it.
            let is_unknown = matches!(unknown_piece, Some(unk) if content == unk);
            if is_unknown {
                continue;
            }
            pieces[id] = Some((content.to_string(), HfTokenKind::Control));
            match content {
                "<s>" | "<|begin_of_text|>" | "<bos>" => {
                    specials.bos = Some(TokenId(id as u32));
                }
                "</s>" | "<|end_of_text|>" | "<eos>" => {
                    specials.eos = Some(TokenId(id as u32));
                }
                _ => {}
            }
        }
    }

    let tokens: Vec<HfToken> = pieces
        .into_iter()
        .map(|entry| {
            let (piece, kind) = entry.ok_or_else(|| HfLoadError::InvalidVocabulary {
                reason: "vocab has a gap".into(),
            })?;
            Ok(HfToken { piece, kind })
        })
        .collect::<Result<_, HfLoadError>>()?;

    let lookup: std::collections::HashMap<&str, u32> = tokens
        .iter()
        .enumerate()
        .map(|(id, t)| (t.piece.as_str(), id as u32))
        .collect();

    let merges_json = model
        .get("merges")
        .and_then(Value::as_array)
        .ok_or(HfLoadError::Missing {
            section: "model.merges",
        })?;
    let mut merges = Vec::with_capacity(merges_json.len());
    for entry in merges_json {
        // HF accepts both `[["a","b"], ...]` and `["a b", ...]`. Support both,
        // since a real Mistral file may use either.
        let (left, right) = match entry {
            Value::Array(parts) if parts.len() == 2 => {
                let left = parts[0].as_str().ok_or_else(|| HfLoadError::InvalidVocabulary {
                    reason: "merge left piece is not a string".into(),
                })?;
                let right = parts[1].as_str().ok_or_else(|| HfLoadError::InvalidVocabulary {
                    reason: "merge right piece is not a string".into(),
                })?;
                (left.to_string(), right.to_string())
            }
            Value::String(pair) => {
                let mut split = pair.splitn(2, ' ');
                let left = split.next().unwrap_or_default().to_string();
                let right = split.next().ok_or_else(|| HfLoadError::InvalidVocabulary {
                    reason: "space-separated merge has no second piece".into(),
                })?;
                (left, right.to_string())
            }
            _ => {
                return Err(HfLoadError::InvalidVocabulary {
                    reason: "merge entry is neither a pair nor a string".into(),
                })
            }
        };
        let left_id = *lookup
            .get(left.as_str())
            .ok_or_else(|| HfLoadError::InvalidVocabulary {
                reason: format!("merge left piece {left:?} is not in the vocabulary"),
            })?;
        let right_id = *lookup
            .get(right.as_str())
            .ok_or_else(|| HfLoadError::InvalidVocabulary {
                reason: format!("merge right piece {right:?} is not in the vocabulary"),
            })?;
        let merged = format!("{left}{right}");
        let output = *lookup
            .get(merged.as_str())
            .ok_or_else(|| HfLoadError::InvalidVocabulary {
                reason: format!("merged piece {merged:?} is not in the vocabulary"),
            })?;
        merges.push(((left_id, right_id), output));
    }

    let tokenizer = HfBpeTokenizer::new(tokens, merges, specials, limits).map_err(|e| {
        HfLoadError::Engine {
            reason: e.to_string(),
        }
    })?;

    Ok(LoadedHfTokenizer {
        tokenizer,
        pre_tokenizer,
        tokenizer_json_sha256: sha256,
    })
}

/// Read and parse a sidecar that was already verified.
///
/// `verified` must have come from `tokenizer_sidecar::verify`/`resolve`; its hash
/// is re-recorded on the result so a later report can name the exact bytes used.
pub fn load(
    verified: &VerifiedSidecar,
    limits: HfBpeLimits,
) -> Result<LoadedHfTokenizer, HfLoadError> {
    let path = Path::new(verified.path());
    let text = std::fs::read_to_string(path).map_err(|e| HfLoadError::Read {
        path: verified.path().to_string(),
        reason: e.to_string(),
    })?;
    parse(&text, verified.sha256().to_string(), limits)
}
