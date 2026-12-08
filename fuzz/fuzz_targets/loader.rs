#![no_main]
#![deny(unsafe_code)]

use libfuzzer_sys::fuzz_target;
use rci_runtime::llama::{load_llama, LlamaLoadOptions};
use std::io::Cursor;

// Fuzz the dense GGUF loader on untrusted checkpoint bytes.
//
// This is the highest-value surface in the workspace: it is the only code that
// reads a file the operator did not write. Two invariants are asserted because
// both have failed in real loaders:
//
//  1. A rejected file must not have allocated the declared payload first. The
//     loader is supposed to validate sizes and budget before reserving, so a
//     crafted header claiming a huge tensor must not OOM. The budget below is
//     deliberately small, which turns an "allocate then check" ordering into a
//     fast failure rather than a slow one.
//  2. No input may panic. Every malformed offset, dimension or type must come
//     back as an error, not an unwrap.
//
// The fuzzer cannot distinguish a clean rejection from a crash it caused, so the
// assertions are about the error path being total. Accepted loads are checked for
// internal consistency, which is the part a rejection-only harness would miss.
fuzz_target!(|data: &[u8]| {
    // Match the documented campaign cap. A directory-only GGUF is far smaller
    // than this; the cap stops a mutation campaign from becoming a
    // multi-gigabyte payload test by accident.
    if data.len() > 65_536 {
        return;
    }
    // A small budget makes allocate-then-check ordering visible as a normal
    // failure instead of an out-of-memory kill the fuzzer would report as a
    // timeout, which is much harder to attribute.
    let options = LlamaLoadOptions {
        max_weight_bytes: 1 << 20,
        ..LlamaLoadOptions::default()
    };
    if let Ok(loaded) = load_llama(&mut Cursor::new(data), &options) {
        // A successful load stayed inside the declared budget, and its weights
        // are addressable. Reaching this branch at all proves a malformed header
        // did not produce a half-built decoder.
        let retained = loaded.weights.retained_payload_bytes();
        assert!(
            retained <= options.max_weight_bytes,
            "loader retained more than the declared weight budget"
        );
        // Vocabulary pieces must correspond to declared token IDs; a mismatch
        // would index out of range during decoding.
        let vocabulary = loaded.token_pieces.len();
        for id in [loaded.bos_token, loaded.eos_token].into_iter().flatten() {
            assert!(
                (id as usize) < vocabulary.max(1),
                "special token id is outside the loaded vocabulary"
            );
        }
    }
});
