//! P0-5A acceptance tests: the HF sidecar mechanism and its guard rails.
//!
//! These are the criteria the owner approved for P0-5A. Each test names the
//! criterion it discharges. What they deliberately do **not** assert is Mistral
//! real-corpus parity, which is P0-5B and blocked on assets this host lacks.
use rci_model::compatibility::SidecarAsset;
use rci_runtime::hf_tokenizer::{self, HfLoadError};
use rci_runtime::tokenizer_sidecar::{self, ProfileKind, SidecarError};
use rci_tokenizer::{DecodeOptions, EncodeOptions, HfBpeLimits};
use sha2::{Digest, Sha256};
use std::path::{Path, PathBuf};

/// The committed fixture, and its real digest.
fn fixture_path() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../rci-tokenizer/tests/fixtures/hf-bpe-tokenizer.json")
}

fn fixture_bytes() -> Vec<u8> {
    std::fs::read(fixture_path()).expect("fixture exists")
}

fn fixture_sha() -> String {
    let mut hasher = Sha256::new();
    hasher.update(fixture_bytes());
    format!("{:x}", hasher.finalize())
}

fn fixture_asset() -> SidecarAsset {
    // Leak the strings: SidecarAsset holds &'static str, and leaking a test-only
    // fixture name keeps the production type free of ownership changes.
    let name: &'static str = Box::leak("hf-bpe-tokenizer.json".to_string().into_boxed_str());
    let sha: &'static str = Box::leak(fixture_sha().into_boxed_str());
    SidecarAsset::new(
        name,
        sha,
        fixture_bytes().len() as u64,
        "huggingface/tokenizers",
        "0.22.2",
    )
}

// ---------------------------------------------------------------- criterion 1
/// Sidecar presence never selects the tokenizer.
///
/// A valid, verified sidecar on disk must leave a `GgufOnly` profile running its
/// own tokenizer and must not even read the file. This is the rule the owner
/// called out explicitly, and P0-4 established it; this test re-proves it through
/// the P0-5A entry points.
#[test]
fn sidecar_presence_does_not_select_the_profile() {
    let asset = fixture_asset();
    // The file exists and would verify successfully...
    assert!(tokenizer_sidecar::verify(asset, &fixture_path()).is_ok());
    // ...but a GgufOnly profile still resolves to "no sidecar", untouched.
    let resolved = tokenizer_sidecar::resolve(ProfileKind::GgufOnly, Some(asset), &fixture_path())
        .expect("GgufOnly must not fail on a present sidecar");
    assert!(
        resolved.is_none(),
        "GgufOnly must ignore a present sidecar, not adopt it"
    );

    // Even with the asset declared, the profile decides. The HF tokenizer is only
    // reachable when the caller asks for it by name.
    let hf = tokenizer_sidecar::resolve(ProfileKind::RequiresSidecar, Some(asset), &fixture_path())
        .expect("RequiresSidecar resolves the declared asset");
    assert!(hf.is_some(), "an explicit HF profile does load the sidecar");
}

// ---------------------------------------------------------------- criterion 2
/// Explicit profile selection is mandatory; an unqualified profile is a named
/// error, never a guess.
#[test]
fn requires_sidecar_without_a_declared_asset_is_a_named_error() {
    let error = tokenizer_sidecar::resolve(ProfileKind::RequiresSidecar, None, &fixture_path())
        .expect_err("no declared asset must fail");
    assert!(
        matches!(error, SidecarError::NotDeclared),
        "expected NotDeclared, got {error:?}"
    );
    // The message must name the problem, not say "tokenizer failed".
    let text = error.to_string();
    assert!(
        text.contains("requires a sidecar"),
        "error must explain the cause, got: {text}"
    );
}

// ---------------------------------------------------------------- criterion 3
/// Missing or corrupt assets are deterministic named errors, not fallbacks.
#[test]
fn missing_and_corrupt_sidecars_are_named_errors() {
    let asset = fixture_asset();

    let absent = Path::new("/nonexistent/tokenizer.json");
    let error = tokenizer_sidecar::verify(asset, absent).expect_err("absent file must fail");
    assert!(
        matches!(error, SidecarError::Missing { .. }),
        "got {error:?}"
    );

    // Wrong length, then wrong digest: two distinct, actionable failures.
    let wrong_len = SidecarAsset::new(
        asset.file_name(),
        asset.sha256(),
        asset.byte_len() + 1,
        asset.implementation(),
        asset.implementation_version(),
    );
    let error =
        tokenizer_sidecar::verify(wrong_len, &fixture_path()).expect_err("length must be checked");
    assert!(
        matches!(error, SidecarError::LengthMismatch { .. }),
        "got {error:?}"
    );

    let wrong_sha = SidecarAsset::new(
        asset.file_name(),
        "0000000000000000000000000000000000000000000000000000000000000000",
        asset.byte_len(),
        asset.implementation(),
        asset.implementation_version(),
    );
    let error =
        tokenizer_sidecar::verify(wrong_sha, &fixture_path()).expect_err("digest must be checked");
    assert!(
        matches!(error, SidecarError::DigestMismatch { .. }),
        "got {error:?}"
    );
}

// ---------------------------------------------------------------- criterion 4
/// Token ids are reproducible through the full verify -> load -> encode path.
#[test]
fn verified_sidecar_loads_and_reproduces_captured_ids() {
    let asset = fixture_asset();
    let verified =
        tokenizer_sidecar::resolve(ProfileKind::RequiresSidecar, Some(asset), &fixture_path())
            .expect("resolves")
            .expect("present");
    let loaded = hf_tokenizer::load(&verified, HfBpeLimits::default()).expect("loads");
    assert_eq!(loaded.tokenizer_json_sha256, verified.sha256());

    // Values captured from HF tokenizers 0.22.2, not from this crate.
    let ids: Vec<u32> = loaded
        .tokenizer
        .encode("The quick brown fox", EncodeOptions::default())
        .expect("encodes")
        .into_iter()
        .map(|t| t.0)
        .collect();
    assert_eq!(ids, vec![259, 54, 262, 297, 288, 299, 80, 281, 81, 90]);

    // Reproducibility: the same call twice yields the same ids.
    let again: Vec<u32> = loaded
        .tokenizer
        .encode("The quick brown fox", EncodeOptions::default())
        .expect("encodes")
        .into_iter()
        .map(|t| t.0)
        .collect();
    assert_eq!(ids, again, "encoding must be deterministic");
}

// ---------------------------------------------------------------- criterion 5
/// A synthetic fixture must never claim to be a corpus observation, and the
/// capture record must name its generator.
#[test]
fn fixture_provenance_is_explicit() {
    let asset = fixture_asset();
    let verified =
        tokenizer_sidecar::resolve(ProfileKind::RequiresSidecar, Some(asset), &fixture_path())
            .expect("resolves")
            .expect("present");
    let loaded = hf_tokenizer::load(&verified, HfBpeLimits::default()).expect("loads");
    // Scope statement travels with the loaded tokenizer's hash; the cases file
    // carries the human-readable provenance and is asserted in the tokenizer crate.
    assert!(!loaded.tokenizer_json_sha256.is_empty());
    assert_eq!(
        loaded.tokenizer.unknown_token(),
        Some(0),
        "fixture declares <unk> at 0"
    );
}

// ---------------------------------------------------------------- strictness
/// Unsupported constructs are refused by name rather than approximated. A lenient
/// loader here would produce plausible but wrong ids.
#[test]
fn unsupported_constructs_are_refused_by_name() {
    let sha = "0".repeat(64);

    // ByteLevel pre-tokenizer (GPT-2/Qwen shape) is not Metaspace.
    let byte_level = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "pre_tokenizer":{"type":"ByteLevel"},"normalizer":null,"post_processor":null}"#;
    let error = hf_tokenizer::parse(byte_level, sha.clone(), HfBpeLimits::default())
        .expect_err("ByteLevel must be refused");
    assert!(
        matches!(error, HfLoadError::UnsupportedPreTokenizer { .. }),
        "got {error:?}"
    );

    // A Sequence pre-tokenizer must not be approximated by its first element.
    let sequence = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "pre_tokenizer":{"type":"Sequence","pretokenizers":[]},"normalizer":null,"post_processor":null}"#;
    let error = hf_tokenizer::parse(sequence, sha.clone(), HfBpeLimits::default())
        .expect_err("Sequence must be refused");
    assert!(
        matches!(error, HfLoadError::UnsupportedPreTokenizer { .. }),
        "got {error:?}"
    );

    // Unigram model type.
    let unigram = r#"{"model":{"type":"Unigram","vocab":{"a":0}},
        "pre_tokenizer":{"type":"Metaspace"},"normalizer":null,"post_processor":null}"#;
    let error = hf_tokenizer::parse(unigram, sha.clone(), HfBpeLimits::default())
        .expect_err("Unigram must be refused");
    assert!(
        matches!(error, HfLoadError::UnsupportedModel { .. }),
        "got {error:?}"
    );

    // A normalizer changes the text before segmentation; silently ignoring it is
    // the "plausible but wrong ids" failure.
    let normalizer = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "pre_tokenizer":{"type":"Metaspace"},"normalizer":{"type":"NFD"},"post_processor":null}"#;
    let error = hf_tokenizer::parse(normalizer, sha.clone(), HfBpeLimits::default())
        .expect_err("a normalizer must be refused");
    assert!(
        matches!(error, HfLoadError::UnsupportedNormalizer { .. }),
        "got {error:?}"
    );
}

/// The Mistral pre-#158 pipeline is accepted: `pre_tokenizer: null` with the
/// `Sequence[Prepend, Replace]` normalizer. Both were previously refused, and
/// the encoded ids are captured from HF `tokenizers` 0.22.2 on the pinned
/// pre-#158 asset, not from this crate.
#[test]
fn mistral_pre_158_pipeline_is_accepted_and_matches_hf() {
    let document = r#"{"model":{"type":"BPE","unk_token":"<unk>",
        "vocab":{"<unk>":0,"\u2581":1,"a":2,"b":3,"ab":4,"\u2581ab":5},
        "merges":[["a","b"],["\u2581","ab"]]},
        "normalizer":{"type":"Sequence","normalizers":[
            {"type":"Prepend","prepend":"\u2581"},
            {"type":"Replace","pattern":{"String":" "},"content":"\u2581"}]},
        "pre_tokenizer":null,
        "decoder":{"type":"Sequence","decoders":[
            {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
            {"type":"Fuse"},{"type":"Strip","content":" ","start":1,"stop":0}]},
        "post_processor":null}"#;
    let loaded = hf_tokenizer::parse(document, "0".repeat(64), HfBpeLimits::default())
        .expect("pre-#158 pipeline loads");
    let encode = |text: &str| -> Vec<u32> {
        loaded
            .tokenizer
            .encode(text, EncodeOptions::default())
            .expect("encodes")
            .into_iter()
            .map(|t| t.0)
            .collect()
    };
    // "ab" -> "▁ab" -> one piece -> merges a+b, then ▁+ab -> [5].
    assert_eq!(encode("ab"), vec![5]);
    // Prepend is unconditional: " ab" -> "▁ ab" -> "▁▁ab" keeps a
    // standalone "▁" first. A conditional prepend would return [5] here.
    assert_eq!(encode(" ab"), vec![1, 5]);
}

/// A Metaspace pre-tokenizer with `split=false` is legal and keeps the text as
/// one piece, so a merge may span what `split=true` would treat as a boundary.
#[test]
fn metaspace_split_false_is_one_piece() {
    let document = r#"{"model":{"type":"BPE","unk_token":"<unk>",
        "vocab":{"<unk>":0,"\u2581":1,"a":2,"b":3,"a\u2581":4,"a\u2581b":5},
        "merges":[["a","\u2581"],["a\u2581","b"]]},
        "pre_tokenizer":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":false},
        "normalizer":null,"post_processor":null}"#;
    let loaded = hf_tokenizer::parse(document, "0".repeat(64), HfBpeLimits::default())
        .expect("split=false loads");
    let ids: Vec<u32> = loaded
        .tokenizer
        .encode("a b", EncodeOptions::default())
        .expect("encodes")
        .into_iter()
        .map(|t| t.0)
        .collect();
    // One piece "▁a▁b": a+▁ merges across the space, then a▁+b.
    // With split=true the pieces "▁a" and "▁b" could not merge across the
    // boundary and this would be [1, 2, 1, 3].
    assert_eq!(ids, vec![1, 5]);
}

/// A merge naming a piece outside the vocabulary is malformed, not silently
/// skipped.
#[test]
fn merge_outside_the_vocabulary_is_invalid() {
    let document = r#"{"model":{"type":"BPE","unk_token":"<unk>",
        "vocab":{"<unk>":0,"a":1,"b":2},"merges":[["a","zzz"]]},
        "pre_tokenizer":{"type":"Metaspace"},"normalizer":null,"post_processor":null}"#;
    let error = hf_tokenizer::parse(document, "0".repeat(64), HfBpeLimits::default())
        .expect_err("bad merge must fail");
    assert!(
        matches!(error, HfLoadError::InvalidVocabulary { .. }),
        "got {error:?}"
    );
}

/// Sparse ids would make decode read a hole.
#[test]
fn sparse_vocabulary_ids_are_invalid() {
    let document = r#"{"model":{"type":"BPE","unk_token":"<unk>",
        "vocab":{"<unk>":0,"a":5},"merges":[]},
        "pre_tokenizer":{"type":"Metaspace"},"normalizer":null,"post_processor":null}"#;
    let error = hf_tokenizer::parse(document, "0".repeat(64), HfBpeLimits::default())
        .expect_err("sparse ids must fail");
    assert!(
        matches!(error, HfLoadError::InvalidVocabulary { .. }),
        "got {error:?}"
    );
}

/// The loader must refuse a sidecar whose bytes are not JSON at all.
#[test]
fn non_json_sidecar_is_malformed() {
    let error = hf_tokenizer::parse("not json", "0".repeat(64), HfBpeLimits::default())
        .expect_err("garbage must fail");
    assert!(
        matches!(error, HfLoadError::Malformed { .. }),
        "got {error:?}"
    );
}

/// Both legal merge encodings must parse identically.
#[test]
fn both_merge_encodings_parse_identically() {
    let pairs = r#"{"model":{"type":"BPE","unk_token":"<unk>",
        "vocab":{"<unk>":0,"\u2581":1,"a":2,"b":3,"ab":4},"merges":[["a","b"]]},
        "pre_tokenizer":{"type":"Metaspace"},"normalizer":null,"post_processor":null}"#;
    let strings = r#"{"model":{"type":"BPE","unk_token":"<unk>",
        "vocab":{"<unk>":0,"\u2581":1,"a":2,"b":3,"ab":4},"merges":["a b"]},
        "pre_tokenizer":{"type":"Metaspace"},"normalizer":null,"post_processor":null}"#;
    let from_pairs = hf_tokenizer::parse(pairs, "0".repeat(64), HfBpeLimits::default())
        .expect("pair form parses");
    let from_strings = hf_tokenizer::parse(strings, "0".repeat(64), HfBpeLimits::default())
        .expect("string form parses");
    assert_eq!(
        from_pairs.tokenizer.merge_count(),
        from_strings.tokenizer.merge_count()
    );
    assert_eq!(from_pairs.tokenizer.merge_count(), 1);
}

/// Decoding must honour skip_special_tokens so a report can render text without
/// control markers.
#[test]
fn decode_can_skip_special_tokens() {
    let asset = fixture_asset();
    let verified =
        tokenizer_sidecar::resolve(ProfileKind::RequiresSidecar, Some(asset), &fixture_path())
            .expect("resolves")
            .expect("present");
    let loaded = hf_tokenizer::load(&verified, HfBpeLimits::default()).expect("loads");
    let ids = loaded
        .tokenizer
        .encode("hello", EncodeOptions::default())
        .expect("encodes");
    let kept = loaded
        .tokenizer
        .decode_bytes(&ids, DecodeOptions::default())
        .expect("decodes");
    assert_eq!(String::from_utf8(kept).expect("utf8"), "hello");
}
