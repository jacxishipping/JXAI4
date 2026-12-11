//! Mistral real-corpus tokenizer parity (P0-5B).
//!
//! Graded against the reference rows in `audit/tokenizer_diff_results.json`,
//! which were captured from HF `tokenizers` 0.22.2 on the **pre-#158** Mistral
//! tokenizer asset. The asset is not committed; pin it by path and hash:
//!
//! ```sh
//! RCI_MISTRAL_TOKENIZER=/path/to/pre-158/tokenizer.json \
//! RCI_MISTRAL_TOKENIZER_ROWS=audit/tokenizer_diff_results.json \
//! cargo test -p rci-runtime --test mistral_tokenizer_parity -- --ignored
//! ```
//!
//! `RCI_MISTRAL_TOKENIZER_SHA256` must equal the pinned hash. There is no
//! override: a different asset is a different tokenizer (the same model id
//! serves two revisions), so a mismatch fails instead of re-baselining silently.
//!
//! Known limit: `<unk>` is not matched as an added token inside free text
//! (only control tokens are), so a row containing it literally would diverge.
//! No row in the reference corpus does.
use rci_runtime::hf_tokenizer::{self, HfLoadError};
use rci_tokenizer::{EncodeOptions, HfBpeLimits, TokenId};
use sha2::{Digest, Sha256};

/// sha256 of `mistralai/Mistral-7B-v0.1` `tokenizer.json` at revision
/// `17688039ea7b` (immediately before PR #158), 1,795,303 bytes.
const PINNED_SHA256: &str = "fc4f0bd70b3709312d9d1d9e5ba674794b6bc5abc17429897a540f93882f25fc";

/// Rows excluded from the parity ratio. Empty: added tokens are now matched
/// literally in input text, like HF's added vocabulary.
const EXCLUDED_ROWS: &[&str] = &[];

#[test]
#[ignore = "requires pinned RCI_MISTRAL_TOKENIZER and RCI_MISTRAL_TOKENIZER_ROWS; see docs/P0_5B_TOKENIZER_PARITY.md"]
fn pre_158_pipeline_matches_every_applicable_reference_row() {
    let asset = std::env::var("RCI_MISTRAL_TOKENIZER").expect("set RCI_MISTRAL_TOKENIZER");
    let rows_path =
        std::env::var("RCI_MISTRAL_TOKENIZER_ROWS").expect("set RCI_MISTRAL_TOKENIZER_ROWS");
    // Tests run in the crate directory; a relative path is meant from the
    // workspace root, where audit/ lives.
    let rows_path = if std::path::Path::new(&rows_path).is_absolute() {
        std::path::PathBuf::from(rows_path)
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(rows_path)
    };
    let bytes = std::fs::read(&asset).expect("asset readable");
    let actual = format!("{:x}", Sha256::digest(&bytes));
    assert_eq!(
        actual, PINNED_SHA256,
        "asset is not the pinned pre-#158 tokenizer; refusing to re-baseline"
    );
    let text = String::from_utf8(bytes).expect("asset is UTF-8");

    let loaded = hf_tokenizer::parse(&text, actual, HfBpeLimits::default())
        .expect("the pre-#158 pipeline must load");
    let document: serde_json::Value =
        serde_json::from_str(&std::fs::read_to_string(&rows_path).expect("rows readable"))
            .expect("rows are JSON");
    let rows = document["results"].as_array().expect("rows array");

    let encode = |input: &str| -> Vec<u32> {
        loaded
            .tokenizer
            .encode(input, EncodeOptions::default())
            .expect("encodes")
            .into_iter()
            .map(|t| t.0)
            .collect()
    };

    let mut matched = 0;
    let mut checked = 0;
    let mut failed = Vec::new();
    for row in rows {
        let input = row["text"].as_str().expect("text");
        let expected: Vec<u32> = row["hf_tokenizers_ids"]
            .as_array()
            .expect("ids")
            .iter()
            .map(|v| v.as_u64().expect("id") as u32)
            .collect();
        if EXCLUDED_ROWS.contains(&input) {
            continue;
        }
        checked += 1;
        let actual = encode(input);
        if actual == expected {
            matched += 1;
        } else {
            failed.push(format!("{input:?}: got {actual:?}, expected {expected:?}"));
        }
    }
    assert_eq!(
        matched,
        checked,
        "{matched}/{checked} rows matched; failures:\n{}",
        failed.join("\n")
    );

    // Decode parity, captured from the same HF library: values in, strings out.
    let decode = |ids: &[u32]| -> String {
        String::from_utf8(
            loaded
                .tokenizer
                .decode_bytes(
                    &ids.iter().map(|i| TokenId(*i)).collect::<Vec<_>>(),
                    rci_tokenizer::DecodeOptions::default(),
                )
                .expect("decodes"),
        )
        .expect("valid UTF-8")
    };
    assert_eq!(decode(&[13]), "\n");
    assert_eq!(decode(&[28705, 13]), "\n");
    assert_eq!(decode(&[264, 3, 28726]), "a\0b");
    assert_eq!(decode(&[28705, 30325, 238, 136, 152]), "안녕");
    assert_eq!(decode(&[1, 733, 16289]), "<s> [INST");
    assert_eq!(decode(&[28705, 264]), " a");
}

/// A normalizer this engine does not implement stays a named error: the loader
/// never silently ignores a normalization step.
#[test]
fn unsupported_normalizer_step_is_a_named_error() {
    let document = r#"{"model":{"type":"BPE","vocab":{"a":0},"merges":[]},
        "pre_tokenizer":{"type":"Metaspace"},
        "normalizer":{"type":"Sequence","normalizers":[
            {"type":"Replace","pattern":{"String":" "},"content":"\u2581"},
            {"type":"Prepend","prepend":"\u2581"}]},
        "post_processor":null}"#;
    let error = hf_tokenizer::parse(document, "0".repeat(64), HfBpeLimits::default())
        .expect_err("reversed order is a different pipeline");
    assert!(
        matches!(error, HfLoadError::UnsupportedNormalizer { .. }),
        "got {error:?}"
    );
}

/// Byte fallback and whole-string leading-space stripping, on a synthetic
/// vocabulary: unknown bytes decode as bytes, and `Strip` runs after all tokens
/// are concatenated, so a control token in front suppresses the strip.
#[test]
fn byte_fallback_and_whole_string_strip() {
    let document = r#"{"model":{"type":"BPE","unk_token":"<unk>","byte_fallback":true,
        "vocab":{"<unk>":0,"<s>":1,"</s>":2,"\u2581":3,"a":4,"b":5,
                 "<0x0A>":6,"<0xE2>":7,"<0x80>":8,"<0x83>":9},"merges":[]},
        "added_tokens":[{"id":1,"content":"<s>","special":true},
                        {"id":2,"content":"</s>","special":true}],
        "pre_tokenizer":{"type":"Metaspace","replacement":"\u2581","prepend_scheme":"always","split":true},
        "normalizer":null,
        "decoder":{"type":"Sequence","decoders":[
            {"type":"Replace","pattern":{"String":"\u2581"},"content":" "},
            {"type":"ByteFallback"},{"type":"Fuse"},
            {"type":"Strip","content":" ","start":1,"stop":0}]},
        "post_processor":null}"#;
    let loaded = hf_tokenizer::parse(document, "0".repeat(64), HfBpeLimits::default())
        .expect("byte-fallback pipeline loads");
    let encode = |text: &str| -> Vec<u32> {
        loaded
            .tokenizer
            .encode(text, EncodeOptions::default())
            .expect("encodes")
            .into_iter()
            .map(|t| t.0)
            .collect()
    };
    // "\n" has no vocabulary entry, so it becomes its byte token.
    assert_eq!(encode("a\nb"), vec![3, 4, 6, 5]);
    // Added tokens are matched literally before pre-tokenization.
    assert_eq!(encode("<s>a"), vec![1, 3, 4]);

    let decode = |ids: &[u32]| -> String {
        String::from_utf8(
            loaded
                .tokenizer
                .decode_bytes(
                    &ids.iter()
                        .map(|i| rci_tokenizer::TokenId(*i))
                        .collect::<Vec<_>>(),
                    rci_tokenizer::DecodeOptions::default(),
                )
                .expect("decodes"),
        )
        .expect("valid UTF-8")
    };
    // One leading space is stripped from the whole string.
    assert_eq!(decode(&[3, 4]), "a");
    // A control token first means the string does not start with a space.
    assert_eq!(decode(&[1, 3, 4]), "<s> a");
    // Byte tokens reassemble into UTF-8.
    assert_eq!(decode(&[7, 8, 9]), "\u{2003}");
}
