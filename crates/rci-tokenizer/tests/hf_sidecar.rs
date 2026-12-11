//! P0-5A: the HF sidecar BPE engine must reproduce values captured from the real
//! HF `tokenizers` library.
//!
//! The fixture `fixtures/hf-bpe-cases.json` records `ids` produced by
//! `tokenizers 0.22.2`, not by this crate. A test that compared this crate to
//! itself would prove nothing, so the expected values are external.
//!
//! Scope: this validates the encoding mechanism and Metaspace semantics. It is
//! **not** a Mistral real-corpus parity claim, which is P0-5B and remains blocked
//! on assets this host does not have.
use rci_tokenizer::{
    DecodeOptions, EncodeOptions, HfBpeLimits, HfBpeTokenizer, HfToken, HfTokenKind, SpecialTokens,
    TokenId,
};

/// Build the tokenizer from the committed `tokenizer.json` fixture.
///
/// Parsed with a minimal hand-rolled JSON reader: `rci-tokenizer` deliberately has
/// no `serde` dependency, and pulling one in for a test would change the crate's
/// dependency surface for a test-only concern. The parser handles exactly the
/// constructs this fixture contains and rejects anything unexpected, so it cannot
/// silently mis-read a different file.
fn load_fixture() -> HfBpeTokenizer {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hf-bpe-tokenizer.json"
    );
    let text = std::fs::read_to_string(path).expect("tokenizer.json fixture is present");
    let value = json::parse(&text).expect("tokenizer.json fixture parses");

    let model = value.get("model").expect("model section");
    assert_eq!(model.get("type").and_then(|v| v.as_str()), Some("BPE"));

    // Vocab: piece -> id.
    let vocab = model
        .get("vocab")
        .expect("vocab")
        .as_object()
        .expect("vocab object");
    let max_id = vocab
        .values()
        .map(|v| v.as_u64().expect("id") as usize)
        .max()
        .expect("nonempty vocab");
    let mut pieces: Vec<Option<(String, HfTokenKind)>> = vec![None; max_id + 1];
    for (piece, id) in vocab {
        let id = id.as_u64().expect("id") as usize;
        pieces[id] = Some((piece.clone(), HfTokenKind::Normal));
    }
    // Classify the specials this fixture declares.
    let mut specials = SpecialTokens {
        bos: None,
        eos: None,
        unknown: None,
    };
    for (id, slot) in pieces.iter_mut().enumerate() {
        let Some((piece, _)) = slot.as_mut() else {
            continue;
        };
        match piece.as_str() {
            "<unk>" => {
                *slot = Some((piece.clone(), HfTokenKind::Unknown));
                specials.unknown = Some(TokenId(id as u32));
            }
            "<s>" => {
                *slot = Some((piece.clone(), HfTokenKind::Control));
                specials.bos = Some(TokenId(id as u32));
            }
            "</s>" => {
                *slot = Some((piece.clone(), HfTokenKind::Control));
                specials.eos = Some(TokenId(id as u32));
            }
            _ => {}
        }
    }
    let tokens: Vec<HfToken> = pieces
        .into_iter()
        .map(|p| {
            let (piece, kind) = p.expect("every id below max is populated");
            HfToken { piece, kind }
        })
        .collect();

    // Merges: [[left, right], ...] in rank order; output id looked up in vocab.
    let merges_json = model
        .get("merges")
        .expect("merges")
        .as_array()
        .expect("merge array");
    let lookup: std::collections::HashMap<&str, u32> = vocab
        .iter()
        .map(|(p, v)| (p.as_str(), v.as_u64().expect("id") as u32))
        .collect();
    let mut merges = Vec::with_capacity(merges_json.len());
    for pair in merges_json {
        let parts = pair.as_array().expect("merge pair");
        assert_eq!(parts.len(), 2, "each merge is a [left, right] pair");
        let left = parts[0].as_str().expect("left piece");
        let right = parts[1].as_str().expect("right piece");
        let left_id = *lookup.get(left).expect("left piece is in the vocab");
        let right_id = *lookup.get(right).expect("right piece is in the vocab");
        let merged = format!("{left}{right}");
        let output = *lookup
            .get(merged.as_str())
            .expect("merged piece is in the vocab");
        merges.push(((left_id, right_id), output));
    }

    HfBpeTokenizer::new(tokens, merges, specials, HfBpeLimits::default())
        .expect("fixture tokenizer builds")
}

/// Read `fixtures/hf-bpe-cases.json` and return `(text, ids)` captured by HF.
fn captured_cases() -> Vec<(String, Vec<u32>)> {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hf-bpe-cases.json"
    );
    let text = std::fs::read_to_string(path).expect("cases fixture is present");
    let value = json::parse(&text).expect("cases fixture parses");
    value
        .get("cases")
        .expect("cases")
        .as_array()
        .expect("cases array")
        .iter()
        .map(|case| {
            let text = case
                .get("text")
                .expect("text")
                .as_str()
                .expect("string")
                .to_string();
            let ids = case
                .get("ids")
                .expect("ids")
                .as_array()
                .expect("ids array")
                .iter()
                .map(|id| id.as_u64().expect("id") as u32)
                .collect();
            (text, ids)
        })
        .collect()
}

#[test]
fn reproduces_hf_captured_ids() {
    let tokenizer = load_fixture();
    let cases = captured_cases();
    assert!(!cases.is_empty(), "fixture must contain cases");
    for (text, expected) in cases {
        let actual = tokenizer
            .encode(&text, EncodeOptions::default())
            .unwrap_or_else(|e| panic!("encoding {text:?} failed: {e}"));
        let actual: Vec<u32> = actual.into_iter().map(|t| t.0).collect();
        assert_eq!(actual, expected, "ids differ from HF capture for {text:?}");
    }
}

#[test]
fn fixture_is_labelled_captured_with_generator_version() {
    let path = concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/fixtures/hf-bpe-cases.json"
    );
    let value = json::parse(&std::fs::read_to_string(path).expect("fixture")).expect("parses");
    let provenance = value.get("provenance").expect("provenance present");
    assert_eq!(
        provenance.get("kind").and_then(|v| v.as_str()),
        Some("captured"),
        "this fixture must be captured, not synthetic"
    );
    assert_eq!(
        provenance.get("generator").and_then(|v| v.as_str()),
        Some("huggingface/tokenizers")
    );
    // The recorded generator version must exist, so provenance cannot be vacuous.
    let version = provenance
        .get("generator_version")
        .and_then(|v| v.as_str())
        .expect("generator_version recorded");
    assert!(!version.is_empty(), "generator_version must not be empty");
    // The fixture's own scope statement must not overclaim parity.
    let scope = provenance
        .get("scope")
        .and_then(|v| v.as_str())
        .expect("scope");
    assert!(
        scope.contains("NOT a claim") || scope.contains("not a claim"),
        "scope must disclaim real-corpus parity, got: {scope}"
    );
}

#[test]
fn decoding_matches_hf_including_its_leading_space_rule() {
    // HF's Metaspace decoder strips exactly one leading space, so these are the
    // reference decoded values - deliberately NOT a round trip.
    let tokenizer = load_fixture();
    let cases = [
        ("The quick brown fox", "The quick brown fox"),
        ("  hello  ", " hello  "),
        ("hello world", "hello world"),
    ];
    for (text, expected) in cases {
        let ids = tokenizer
            .encode(text, EncodeOptions::default())
            .expect("encodes");
        let bytes = tokenizer
            .decode_bytes(&ids, DecodeOptions::default())
            .expect("decodes");
        let decoded = String::from_utf8(bytes).expect("utf8");
        assert_eq!(decoded, expected, "decode differs from HF for {text:?}");
    }
}

#[test]
fn empty_input_yields_no_tokens() {
    let tokenizer = load_fixture();
    assert!(
        tokenizer
            .encode("", EncodeOptions::default())
            .expect("encodes")
            .is_empty()
    );
}

#[test]
fn repeated_spaces_are_not_a_round_trip() {
    // Pinning the asymmetry: a future "fix" that makes encode/decode a strict
    // inverse would silently diverge from HF.
    let tokenizer = load_fixture();
    let ids = tokenizer
        .encode("  hello  ", EncodeOptions::default())
        .expect("encodes");
    let decoded = String::from_utf8(
        tokenizer
            .decode_bytes(&ids, DecodeOptions::default())
            .expect("decodes"),
    )
    .expect("utf8");
    assert_ne!(decoded, "  hello  ", "HF does not round-trip double spaces");
}

#[test]
fn unknown_character_is_a_named_error_when_no_unk_declared() {
    let tokens = vec![HfToken {
        piece: "a".to_string(),
        kind: HfTokenKind::Normal,
    }];
    let tokenizer = HfBpeTokenizer::new(
        tokens,
        Vec::new(),
        SpecialTokens {
            bos: None,
            eos: None,
            unknown: None,
        },
        HfBpeLimits::default(),
    )
    .expect("builds");
    let error = tokenizer
        .encode("zz", EncodeOptions::default())
        .expect_err("must reject unencodable text");
    assert!(
        matches!(error, rci_tokenizer::TokenizerError::InvalidVocabulary(_)),
        "expected a named vocabulary error, got {error:?}"
    );
}

#[test]
fn merge_order_is_by_rank_not_by_score() {
    // Metaspace always injects `▁`, so the vocabulary must contain it for any
    // encode to succeed. Include it as a token that never participates in merges.
    let tokens = vec![
        HfToken {
            piece: "\u{2581}".into(),
            kind: HfTokenKind::Normal,
        },
        HfToken {
            piece: "a".into(),
            kind: HfTokenKind::Normal,
        },
        HfToken {
            piece: "b".into(),
            kind: HfTokenKind::Normal,
        },
        HfToken {
            piece: "c".into(),
            kind: HfTokenKind::Normal,
        },
        HfToken {
            piece: "ab".into(),
            kind: HfTokenKind::Normal,
        },
        HfToken {
            piece: "bc".into(),
            kind: HfTokenKind::Normal,
        },
        HfToken {
            piece: "abc".into(),
            kind: HfTokenKind::Normal,
        },
    ];
    let specials = SpecialTokens {
        bos: None,
        eos: None,
        unknown: None,
    };

    // Rank 0: (a, b) -> "ab"; rank 1: (ab, c) -> "abc". Greedy rank order gives
    // one token for the text "abc".
    let left_first = HfBpeTokenizer::new(
        tokens.clone(),
        vec![((1u32, 2u32), 4u32), ((4u32, 3u32), 6u32)],
        specials,
        HfBpeLimits::default(),
    )
    .expect("builds");
    let ids: Vec<u32> = left_first
        .encode("abc", EncodeOptions::default())
        .expect("encodes")
        .into_iter()
        .map(|t| t.0)
        .collect();
    // [▁][abc] - the marker is its own piece, then abc merged.
    assert_eq!(ids, vec![0, 6], "rank order must merge a+b then ab+c");

    // Reversing the ranks changes the outcome: (b, c) is applied first, then the
    // remaining "a" cannot merge because no (a, bc) rule exists. This proves the
    // engine follows rank, not left-to-right adjacency.
    let right_first = HfBpeTokenizer::new(
        tokens,
        vec![((2u32, 3u32), 5u32), ((1u32, 2u32), 4u32)],
        specials,
        HfBpeLimits::default(),
    )
    .expect("builds");
    let ids: Vec<u32> = right_first
        .encode("abc", EncodeOptions::default())
        .expect("encodes")
        .into_iter()
        .map(|t| t.0)
        .collect();
    assert_eq!(ids, vec![0, 1, 5], "lower rank (b,c) wins, leaving a + bc");
}

/// A minimal JSON reader sufficient for these fixtures, with no serde dependency.
mod json {
    use std::collections::BTreeMap;

    #[derive(Debug, Clone)]
    pub enum Value {
        Null,
        Bool,
        Number(f64),
        String(String),
        Array(Vec<Value>),
        Object(BTreeMap<String, Value>),
    }

    impl Value {
        pub fn get(&self, key: &str) -> Option<&Value> {
            match self {
                Value::Object(map) => map.get(key),
                _ => None,
            }
        }
        pub fn as_str(&self) -> Option<&str> {
            match self {
                Value::String(s) => Some(s),
                _ => None,
            }
        }
        pub fn as_u64(&self) -> Option<u64> {
            match self {
                Value::Number(n) => Some(*n as u64),
                _ => None,
            }
        }
        pub fn as_array(&self) -> Option<&Vec<Value>> {
            match self {
                Value::Array(a) => Some(a),
                _ => None,
            }
        }
        pub fn as_object(&self) -> Option<&BTreeMap<String, Value>> {
            match self {
                Value::Object(m) => Some(m),
                _ => None,
            }
        }
    }

    pub fn parse(text: &str) -> Result<Value, String> {
        let bytes: Vec<char> = text.chars().collect();
        let mut pos = 0usize;
        let value = parse_value(&bytes, &mut pos)?;
        skip_ws(&bytes, &mut pos);
        if pos != bytes.len() {
            return Err(format!("trailing input at {pos}"));
        }
        Ok(value)
    }

    fn skip_ws(b: &[char], pos: &mut usize) {
        while *pos < b.len() && matches!(b[*pos], ' ' | '\t' | '\n' | '\r') {
            *pos += 1;
        }
    }

    fn parse_value(b: &[char], pos: &mut usize) -> Result<Value, String> {
        skip_ws(b, pos);
        match b.get(*pos) {
            Some('{') => parse_object(b, pos),
            Some('[') => parse_array(b, pos),
            Some('"') => Ok(Value::String(parse_string(b, pos)?)),
            Some('t') => expect(b, pos, "true", Value::Bool),
            Some('f') => expect(b, pos, "false", Value::Bool),
            Some('n') => expect(b, pos, "null", Value::Null),
            Some(_) => parse_number(b, pos),
            None => Err("unexpected end".into()),
        }
    }

    fn expect(b: &[char], pos: &mut usize, word: &str, value: Value) -> Result<Value, String> {
        for expected in word.chars() {
            if b.get(*pos) != Some(&expected) {
                return Err(format!("expected {word} at {pos}"));
            }
            *pos += 1;
        }
        Ok(value)
    }

    fn parse_object(b: &[char], pos: &mut usize) -> Result<Value, String> {
        *pos += 1; // {
        let mut map = BTreeMap::new();
        skip_ws(b, pos);
        if b.get(*pos) == Some(&'}') {
            *pos += 1;
            return Ok(Value::Object(map));
        }
        loop {
            skip_ws(b, pos);
            let key = parse_string(b, pos)?;
            skip_ws(b, pos);
            if b.get(*pos) != Some(&':') {
                return Err(format!("expected : at {pos}"));
            }
            *pos += 1;
            let value = parse_value(b, pos)?;
            map.insert(key, value);
            skip_ws(b, pos);
            match b.get(*pos) {
                Some(',') => *pos += 1,
                Some('}') => {
                    *pos += 1;
                    return Ok(Value::Object(map));
                }
                _ => return Err(format!("expected , or }} at {pos}")),
            }
        }
    }

    fn parse_array(b: &[char], pos: &mut usize) -> Result<Value, String> {
        *pos += 1; // [
        let mut items = Vec::new();
        skip_ws(b, pos);
        if b.get(*pos) == Some(&']') {
            *pos += 1;
            return Ok(Value::Array(items));
        }
        loop {
            items.push(parse_value(b, pos)?);
            skip_ws(b, pos);
            match b.get(*pos) {
                Some(',') => *pos += 1,
                Some(']') => {
                    *pos += 1;
                    return Ok(Value::Array(items));
                }
                _ => return Err(format!("expected , or ] at {pos}")),
            }
        }
    }

    fn parse_string(b: &[char], pos: &mut usize) -> Result<String, String> {
        if b.get(*pos) != Some(&'"') {
            return Err(format!("expected string at {pos}"));
        }
        *pos += 1;
        let mut out = String::new();
        loop {
            let Some(&ch) = b.get(*pos) else {
                return Err("unterminated string".into());
            };
            *pos += 1;
            match ch {
                '"' => return Ok(out),
                '\\' => {
                    let Some(&esc) = b.get(*pos) else {
                        return Err("unterminated escape".into());
                    };
                    *pos += 1;
                    match esc {
                        '"' => out.push('"'),
                        '\\' => out.push('\\'),
                        '/' => out.push('/'),
                        'b' => out.push('\u{8}'),
                        'f' => out.push('\u{c}'),
                        'n' => out.push('\n'),
                        'r' => out.push('\r'),
                        't' => out.push('\t'),
                        'u' => {
                            let mut code = 0u32;
                            for _ in 0..4 {
                                let Some(&h) = b.get(*pos) else {
                                    return Err("short \\u escape".into());
                                };
                                *pos += 1;
                                let digit =
                                    h.to_digit(16).ok_or_else(|| format!("bad hex {h:?}"))?;
                                code = code * 16 + digit;
                            }
                            out.push(
                                char::from_u32(code)
                                    .ok_or_else(|| format!("bad scalar {code:x}"))?,
                            );
                        }
                        other => return Err(format!("bad escape {other:?}")),
                    }
                }
                other => out.push(other),
            }
        }
    }

    fn parse_number(b: &[char], pos: &mut usize) -> Result<Value, String> {
        let start = *pos;
        if b.get(*pos) == Some(&'-') {
            *pos += 1;
        }
        while let Some(&ch) = b.get(*pos) {
            if ch.is_ascii_digit() || matches!(ch, '.' | 'e' | 'E' | '+' | '-') {
                *pos += 1;
            } else {
                break;
            }
        }
        let text: String = b[start..*pos].iter().collect();
        text.parse::<f64>()
            .map(Value::Number)
            .map_err(|e| format!("bad number {text:?}: {e}"))
    }
}
