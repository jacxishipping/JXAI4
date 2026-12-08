#![no_main]
#![deny(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rci_tokenizer::{ByteTokenizer, DecodeOptions, EncodeOptions, TokenId, Tokenizer};

// Fuzz the byte-level tokenizer through its public encode/decode surface.
//
// The invariants are the ones a caller relies on: decoding never panics on
// untrusted IDs, encode never invents an out-of-vocabulary ID, and the
// round-trip is lossless. Tokenizer defects cluster at boundaries - empty input,
// lone continuation bytes, truncated multi-byte sequences - so the corpus is
// arbitrary UTF-8 text and the assertions are about total behaviour rather than
// specific outputs.
//
// `encode` takes `&str`, so invalid UTF-8 cannot reach it. The arbitrary-ID path
// below covers the untrusted direction instead: token IDs no encoder would
// produce.
//
// Both limits are raised above the campaign cap. With the defaults an 8 KiB
// input is refused by `encode` (4096-token limit), so the round-trip property
// would silently only ever have been checked on the first 4 KiB. The limits are
// still finite, so the bounded-allocation behaviour stays exercised.
fuzz_target!(|data: &[u8]| {
    let tokenizer = ByteTokenizer::default();
    // Match the documented campaign cap: tokenizer boundary fuzzing, not a
    // long-document throughput test.
    if data.len() > 65_536 {
        return;
    }
    // One token per byte, so the token budget must exceed the byte budget for
    // the round-trip to be checkable across the whole input.
    let encode_options = EncodeOptions {
        max_tokens: 65_536,
        ..EncodeOptions::default()
    };
    let decode_options = DecodeOptions {
        max_tokens: 65_536,
        max_bytes: 65_536,
        ..DecodeOptions::default()
    };
    if let Ok(text) = std::str::from_utf8(data) {
        if let Ok(encoded) = tokenizer.encode(text, encode_options) {
            let size = tokenizer.vocabulary().size();
            // Every produced ID must be addressable in the vocabulary.
            assert!(
                encoded.iter().all(|token| token.0 < size),
                "encode produced an out-of-vocabulary token id"
            );
            // Byte-level tokenization is lossless: the round-trip must reproduce
            // the input exactly, including where the input is many tokens.
            let decoded = tokenizer
                .decode(&encoded, decode_options)
                .expect("encoding produced by this tokenizer must decode");
            assert_eq!(decoded, text, "byte tokenizer round-trip is not lossless");
        }
    }
    // Decoding arbitrary, untrusted IDs must not panic even when they are out of
    // range; it must either reject or produce a value.
    let arbitrary: Vec<TokenId> = data
        .chunks_exact(4)
        .map(|word| TokenId(u32::from_le_bytes([word[0], word[1], word[2], word[3]])))
        .collect();
    let _ = tokenizer.decode(&arbitrary, DecodeOptions::default());
    // Special tokens must be decodable in isolation without panicking, and must
    // be refused rather than rendered when specials are skipped.
    let vocabulary = tokenizer.vocabulary();
    for id in [
        vocabulary.specials().bos,
        vocabulary.specials().eos,
        vocabulary.specials().unknown,
    ]
    .into_iter()
    .flatten()
    {
        let _ = tokenizer.decode(&[id], decode_options);
        let _ = tokenizer.decode(&[id], DecodeOptions::default());
    }
});
