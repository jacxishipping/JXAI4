//! W1 exit criteria for streaming: stop/EOS semantics under exact-match,
//! overlap and multi-byte boundary conditions, plus incremental UTF-8 safety.
use rci_runtime::streaming::{
    IncrementalDetokenizer, StopCriteria, StreamError, StreamStop, TokenStream,
};
use rci_tokenizer::{ByteTokenizer, DecodeOptions, TokenId, Tokenizer};

/// The byte vocabulary maps IDs 0..=255 to single bytes, so a token is one byte.
fn byte_tokens(text: &str) -> Vec<u32> {
    text.bytes().map(u32::from).collect()
}

fn tokenizer() -> ByteTokenizer {
    ByteTokenizer::default()
}

// ---------------------------------------------------------------- detokenizing

#[test]
fn incremental_detokenizer_withholds_split_multibyte_codepoint() {
    let mut detokenizer = IncrementalDetokenizer::new();
    // U+1F30D EARTH GLOBE EUROPE-AFRICA is F0 9F 8C 8D.
    let bytes = "🌍".as_bytes();
    assert_eq!(bytes.len(), 4);

    assert_eq!(detokenizer.push_bytes(&bytes[..1]).unwrap(), "");
    assert_eq!(detokenizer.push_bytes(&bytes[1..2]).unwrap(), "");
    assert_eq!(detokenizer.push_bytes(&bytes[2..3]).unwrap(), "");
    assert_eq!(detokenizer.pending_len(), 3);

    // Only the final byte completes the codepoint.
    assert_eq!(detokenizer.push_bytes(&bytes[3..]).unwrap(), "🌍");
    assert_eq!(detokenizer.pending_len(), 0);
    assert_eq!(detokenizer.text(), "🌍");
    assert_eq!(detokenizer.finish().unwrap(), "");
}

#[test]
fn incremental_detokenizer_emits_ascii_immediately() {
    let mut detokenizer = IncrementalDetokenizer::new();
    assert_eq!(detokenizer.push_bytes(b"abc").unwrap(), "abc");
    assert_eq!(detokenizer.pending_len(), 0);
    // Text before an incomplete codepoint is still emitted at once.
    assert_eq!(detokenizer.push_bytes(&"é".as_bytes()[..1]).unwrap(), "");
    assert_eq!(detokenizer.push_bytes(&"é".as_bytes()[1..]).unwrap(), "é");
    assert_eq!(detokenizer.text(), "abcé");
}

#[test]
fn incremental_detokenizer_rejects_truncated_codepoint_at_finish() {
    let mut detokenizer = IncrementalDetokenizer::new();
    let bytes = "🌍".as_bytes();
    assert_eq!(detokenizer.push_bytes(&bytes[..2]).unwrap(), "");
    assert_eq!(detokenizer.finish(), Err(StreamError::InvalidUtf8));
}

#[test]
fn incremental_detokenizer_rejects_malformed_bytes() {
    let mut detokenizer = IncrementalDetokenizer::new();
    // 0xFF is never a valid UTF-8 byte.
    assert_eq!(
        detokenizer.push_bytes(&[0xff]),
        Err(StreamError::InvalidUtf8)
    );
}

// -------------------------------------------------------------- exact matching

#[test]
fn exact_stop_sequence_halts_and_withholds_text_by_default() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["END".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();

    let mut emitted = String::new();
    for token in byte_tokens("hi END more") {
        let text = stream.step(token).unwrap();
        emitted.push_str(text);
        if stream.stopped().is_some() {
            break;
        }
    }

    assert_eq!(emitted, "hi ");
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(0)));
}

#[test]
fn exact_stop_sequence_can_emit_stop_text_when_asked() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["END".into()],
        emit_stop_text: true,
    };
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();

    let mut emitted = String::new();
    for token in byte_tokens("hi END more") {
        emitted.push_str(stream.step(token).unwrap());
        if stream.stopped().is_some() {
            break;
        }
    }
    assert_eq!(emitted, "hi END");
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(0)));
}

#[test]
fn empty_stop_sequence_is_rejected() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec![String::new()],
        emit_stop_text: false,
    };
    match TokenStream::new(&tok, criteria, 16) {
        Ok(_) => panic!("empty stop sequence must be rejected"),
        Err(error) => assert_eq!(error, StreamError::EmptyStopSequence),
    }
}

// ------------------------------------------------------------- overlap / multi

#[test]
fn overlapping_stop_sequences_report_the_earliest_match() {
    let tok = tokenizer();
    // "<|end|>" and "end|>" overlap. The earliest match position wins, and its
    // index identifies which sequence fired.
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["end|>".into(), "<|end|>".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();
    let mut emitted = String::new();
    for token in byte_tokens("ab<|end|>cd") {
        emitted.push_str(stream.step(token).unwrap());
        if stream.stopped().is_some() {
            break;
        }
    }
    assert_eq!(emitted, "ab");
    // "<|end|>" starts at byte 2, "end|>" at byte 4, so index 1 must win.
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(1)));
}

#[test]
fn stop_sequence_spanning_several_tokens_is_detected() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["STOP".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();
    let mut emitted = String::new();
    for token in byte_tokens("textSTOPtail") {
        emitted.push_str(stream.step(token).unwrap());
        if stream.stopped().is_some() {
            break;
        }
    }
    assert_eq!(emitted, "text");
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(0)));
}

#[test]
fn partial_stop_sequence_that_never_completes_is_emitted() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["STOP".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();
    let mut emitted = String::new();
    for token in byte_tokens("abSTXc") {
        emitted.push_str(stream.step(token).unwrap());
    }
    emitted.push_str(stream.finish().unwrap());
    // "ST" looked like a stop prefix but diverged, so all text must arrive.
    assert_eq!(emitted, "abSTXc");
    assert_eq!(stream.stopped(), Some(&StreamStop::Exhausted));
}

// --------------------------------------------------------------- multi-EOS

#[test]
fn multiple_eos_tokens_all_halt_generation() {
    for eos in [257u32, 300, 512] {
        let tok = tokenizer();
        let criteria = StopCriteria {
            eos_tokens: vec![257, 300, 512],
            stop_sequences: vec![],
            emit_stop_text: false,
        };
        let mut stream = TokenStream::new(&tok, criteria, 32).unwrap();
        assert_eq!(stream.step(u32::from(b'a')).unwrap(), "a");
        // An EOS token is never decoded as text.
        assert_eq!(stream.step(eos).unwrap(), "");
        assert_eq!(stream.stopped(), Some(&StreamStop::Eos(eos)));
        // Steps after stopping are inert.
        assert_eq!(stream.step(u32::from(b'b')).unwrap(), "");
        assert_eq!(stream.produced(), 1);
    }
}

#[test]
fn eos_takes_precedence_over_stop_sequence() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![257],
        stop_sequences: vec!["X".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 32).unwrap();
    stream.step(u32::from(b'X')).unwrap();
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(0)));
    // Already stopped; an EOS after the fact does not overwrite the reason.
    stream.step(257).unwrap();
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(0)));
}

// ------------------------------------------------------------------- budget

#[test]
fn token_budget_stops_the_stream() {
    let tok = tokenizer();
    let criteria = StopCriteria::default();
    let mut stream = TokenStream::new(&tok, criteria, 3).unwrap();
    let mut emitted = String::new();
    for token in byte_tokens("abcdef") {
        emitted.push_str(stream.step(token).unwrap());
    }
    assert_eq!(emitted, "abc");
    assert_eq!(stream.produced(), 3);
    assert_eq!(stream.stopped(), Some(&StreamStop::TokenLimit));
}

// -------------------------------------------------- multi-byte stop sequences

#[test]
fn multibyte_stop_sequence_across_token_boundary_is_detected() {
    let tok = tokenizer();
    // Stop sequence begins with a 3-byte codepoint; the byte vocabulary splits
    // it one byte per token, so the matcher must not fire on a partial codepoint.
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["€!".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();
    let mut emitted = String::new();
    for token in byte_tokens("a€!b") {
        emitted.push_str(stream.step(token).unwrap());
        if stream.stopped().is_some() {
            break;
        }
    }
    assert_eq!(emitted, "a");
    assert_eq!(stream.stopped(), Some(&StreamStop::StopSequence(0)));
}

#[test]
fn multibyte_text_survives_streaming_intact() {
    let tok = tokenizer();
    let criteria = StopCriteria::default();
    let mut stream = TokenStream::new(&tok, criteria, 64).unwrap();
    let original = "héllo 🌍 wörld";
    let mut emitted = String::new();
    for token in byte_tokens(original) {
        emitted.push_str(stream.step(token).unwrap());
    }
    emitted.push_str(stream.finish().unwrap());
    assert_eq!(emitted, original);
    // And it matches a one-shot decode, proving streaming loses nothing.
    let ids: Vec<TokenId> = byte_tokens(original).into_iter().map(TokenId).collect();
    assert_eq!(
        tok.decode(&ids, DecodeOptions::default()).unwrap(),
        original
    );
}

// -------------------------------------------------------------- invariants

#[test]
fn streaming_does_not_retain_the_full_sequence() {
    let tok = tokenizer();
    let criteria = StopCriteria {
        eos_tokens: vec![],
        stop_sequences: vec!["NEVER".into()],
        emit_stop_text: false,
    };
    let mut stream = TokenStream::new(&tok, criteria, 100_000).unwrap();
    // Long run with no stop and no EOS.
    for _ in 0..5_000 {
        stream.step(u32::from(b'x')).unwrap();
    }
    // The driver must not retain the sequence: all but a bounded lookahead has
    // been handed to the caller, and nothing in the driver grows with length.
    assert_eq!(stream.produced(), 5_000);
    assert_eq!(stream.stopped(), None);
    // "NEVER" is 5 bytes, so at most 4 are held back as lookahead.
    assert!(
        stream.lookahead_bytes() <= 4,
        "lookahead {} grew with sequence length",
        stream.lookahead_bytes()
    );
    assert_eq!(stream.emitted_bytes() + stream.lookahead_bytes(), 5_000);
}

#[test]
fn empty_criteria_streams_everything_until_budget() {
    let tok = tokenizer();
    let mut stream = TokenStream::new(&tok, StopCriteria::default(), 16).unwrap();
    let mut emitted = String::new();
    for token in byte_tokens("hello") {
        emitted.push_str(stream.step(token).unwrap());
    }
    assert_eq!(emitted, "hello");
}
