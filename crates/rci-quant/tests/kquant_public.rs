//! P0-6 acceptance: K-quant formats through the **public** API.
//!
//! Every expected value comes from the pinned ggml library fixtures
//! (`kquant.provenance.json`), never from this crate's own decoder. The unit
//! tests in `src/kquant.rs` exercise the free functions; these go through
//! `QuantMatrix`, `decode_block` and `decode_row`, which is what a loader and a
//! kernel actually call.
use rci_quant::{QuantError, QuantFormat, QuantMatrix};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const PATTERNS: [&str; 4] = ["ramp", "ranged", "signed", "tiny"];

fn read(name: &str) -> Vec<u8> {
    let path = format!("{FIXTURES}/{name}");
    std::fs::read(&path).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

fn expected(name: &str) -> Vec<f32> {
    read(name)
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// Post-3.0.0, `QuantFormat` is `#[non_exhaustive]`, so an in-crate match needs a
/// catch-all to compile. It must never be reachable here: a silent `_` arm would
/// let a future format pass these tests without being tested.
fn k_formats() -> Vec<(QuantFormat, &'static str, usize, usize)> {
    vec![
        (QuantFormat::Q4_K, "q4_K", 144, 256),
        (QuantFormat::Q6_K, "q6_K", 210, 256),
    ]
}

/// The formats really are the ones this test thinks they are.
#[test]
fn k_formats_report_ggml_dimensions() {
    for (format, _, block_bytes, block_elements) in k_formats() {
        assert_eq!(format.block_bytes(), block_bytes, "{format:?} block bytes");
        assert_eq!(
            format.block_elements(),
            block_elements,
            "{format:?} block elements"
        );
        assert!(!format.is_scalar_float(), "{format:?} is not scalar float");
    }
    assert_eq!(QuantFormat::Q4_K.gguf_type_id(), 12);
    assert_eq!(QuantFormat::Q6_K.gguf_type_id(), 14);
    assert_eq!(
        QuantFormat::from_gguf_type_id(12).unwrap(),
        QuantFormat::Q4_K
    );
    assert_eq!(
        QuantFormat::from_gguf_type_id(14).unwrap(),
        QuantFormat::Q6_K
    );
}

/// `decode_block` through the public API, bit-exact against ggml.
///
/// The block is a whole row here, so `width` and `columns` agree.
#[test]
fn decode_block_matches_ggml_bit_for_bit() {
    for (format, tag, _, width) in k_formats() {
        for pattern in PATTERNS {
            let blocks = read(&format!("{tag}.{pattern}.blocks.bin"));
            let reference = expected(&format!("{tag}.{pattern}.decoded.bin"));
            let matrix = QuantMatrix::new(format, 1, width, &blocks)
                .unwrap_or_else(|e| panic!("{tag}.{pattern}: {e:?}"));

            let mut out = vec![0.0f32; width];
            matrix
                .decode_block(0, 0, &mut out)
                .unwrap_or_else(|e| panic!("{tag}.{pattern} decode_block: {e:?}"));

            for (index, (actual, want)) in out.iter().zip(&reference).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    want.to_bits(),
                    "{tag}.{pattern}: element {index} is {actual} ({:#010x}), \
                     ggml reference is {want} ({:#010x})",
                    actual.to_bits(),
                    want.to_bits()
                );
            }
        }
    }
}

/// The same values via `decode_row`, which uses the format-derived chunk width.
#[test]
fn decode_row_matches_ggml_bit_for_bit() {
    for (format, tag, _, width) in k_formats() {
        for pattern in PATTERNS {
            let blocks = read(&format!("{tag}.{pattern}.blocks.bin"));
            let reference = expected(&format!("{tag}.{pattern}.decoded.bin"));
            let matrix = QuantMatrix::new(format, 1, width, &blocks).expect("matrix construction");

            let mut row = vec![0.0f32; width];
            matrix
                .decode_row(0, &mut row)
                .unwrap_or_else(|e| panic!("{tag}.{pattern} decode_row: {e:?}"));

            for (index, (actual, want)) in row.iter().zip(&reference).enumerate() {
                assert_eq!(
                    actual.to_bits(),
                    want.to_bits(),
                    "{tag}.{pattern} decode_row: element {index} differs from ggml"
                );
            }
        }
    }
}

/// A caller that sized its buffer for 32 elements must be refused, not partially
/// written. This is the regression guard for the fixed-width buffer the old
/// `decode_block` signature invited.
#[test]
fn decode_block_rejects_a_buffer_narrower_than_the_block() {
    for (format, tag, _, width) in k_formats() {
        let blocks = read(&format!("{tag}.ramp.blocks.bin"));
        let matrix = QuantMatrix::new(format, 1, width, &blocks).expect("matrix");
        let mut too_small = [0.0f32; 32];
        assert_eq!(
            matrix.decode_block(0, 0, &mut too_small),
            Err(QuantError::Index),
            "{tag} accepted a 32-wide buffer for a 256-element block"
        );
        // And nothing was written on the way to the error.
        assert!(
            too_small.iter().all(|v| *v == 0.0),
            "{tag} wrote before error"
        );
    }
}

/// A width that is not a whole number of 256-element blocks is a typed error at
/// construction: never a partial or padded block.
#[test]
fn non_multiple_of_256_columns_is_a_typed_error() {
    for (format, tag, block_bytes, _) in k_formats() {
        for columns in [1usize, 32, 128, 255, 257, 300] {
            let bytes = vec![0u8; block_bytes * 2];
            // QuantMatrix is not PartialEq, so compare the error, not the Ok side.
            assert_eq!(
                QuantMatrix::new(format, 1, columns, &bytes).unwrap_err(),
                QuantError::BlockWidth,
                "{tag} accepted columns={columns}"
            );
        }
    }
}

/// One block row is valid; two blocks are valid; the byte length must match
/// exactly, so a truncated final block cannot slip through.
#[test]
fn block_count_must_match_the_payload_exactly() {
    for (format, tag, block_bytes, _) in k_formats() {
        for blocks in [1usize, 2, 4] {
            let columns = blocks * 256;
            let good = vec![0u8; block_bytes * blocks];
            assert!(
                QuantMatrix::new(format, 1, columns, &good).is_ok(),
                "{tag} rejected {blocks} well-formed block(s)"
            );
            let short = vec![0u8; block_bytes * blocks - 1];
            assert!(
                QuantMatrix::new(format, 1, columns, &short).is_err(),
                "{tag} accepted a truncated block payload"
            );
        }
    }
}

/// A non-finite Q6_K super-scale must be detected at the format's real offset
/// (`[208..210)`), not at Q4_0's `[0..2)`. Poisoning byte 0 would hit the low
/// codes and must *not* be reported as a non-finite scale.
#[test]
fn q6_k_non_finite_scale_is_read_from_its_own_offset() {
    let mut blocks = read("q6_K.ramp.blocks.bin");
    // 0x7C00 is +inf in FP16.
    blocks[208] = 0x00;
    blocks[209] = 0x7C;
    assert_eq!(
        QuantMatrix::new(QuantFormat::Q6_K, 1, 256, &blocks).unwrap_err(),
        QuantError::NonFiniteScale { block: 0 }
    );

    // Writing the same bit pattern at offset 0 is not the Q6_K scale.
    let mut blocks = read("q6_K.ramp.blocks.bin");
    blocks[0] = 0x00;
    blocks[1] = 0x7C;
    assert!(
        QuantMatrix::new(QuantFormat::Q6_K, 1, 256, &blocks).is_ok(),
        "Q6_K scale was read from offset 0 instead of [208..210)"
    );
}

/// Q4_K keeps its super-scale at `[0..2)`, so that offset *is* the scale.
#[test]
fn q4_k_non_finite_scale_is_detected() {
    let mut blocks = read("q4_K.ramp.blocks.bin");
    blocks[0] = 0x00;
    blocks[1] = 0x7C;
    assert_eq!(
        QuantMatrix::new(QuantFormat::Q4_K, 1, 256, &blocks).unwrap_err(),
        QuantError::NonFiniteScale { block: 0 }
    );
}
