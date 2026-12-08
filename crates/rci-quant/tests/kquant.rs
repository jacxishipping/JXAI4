//! K-quant super-block decoding against blocks written by ggml.
//!
//! Both the compressed blocks and the expected floats come from the pinned ggml
//! library (`quantize_row_q*_K_ref` then `dequantize_row_q*_K`), so these tests
//! fail if this decoder disagrees with the format's actual definition. A fixture
//! this crate produced itself would only prove the code had not changed.

use rci_quant::kquant::{
    Q4_K_BLOCK_BYTES, Q6_K_BLOCK_BYTES, SUPER_BLOCK_ELEMENTS, decode_q4_k, decode_q6_k,
};

const FIXTURES: &str = concat!(env!("CARGO_MANIFEST_DIR"), "/tests/fixtures");
const PATTERNS: [&str; 4] = ["ramp", "ranged", "signed", "tiny"];

fn read(name: &str) -> Vec<u8> {
    let path = format!("{FIXTURES}/{name}");
    std::fs::read(&path).unwrap_or_else(|error| panic!("read {path}: {error}"))
}

fn expected(name: &str) -> Vec<f32> {
    let bytes = read(name);
    assert_eq!(bytes.len(), SUPER_BLOCK_ELEMENTS * 4, "reference length");
    bytes
        .chunks_exact(4)
        .map(|word| f32::from_le_bytes([word[0], word[1], word[2], word[3]]))
        .collect()
}

/// Compare with bit equality, not a tolerance.
///
/// The reference is a deterministic sequence of FP32 multiplies and one
/// subtraction on exactly representable inputs, so any difference at all means
/// this decoder computes something else. A tolerance here would hide precisely
/// the reassociation and wrong-shift mistakes these layouts invite.
fn assert_bit_identical(actual: &[f32; SUPER_BLOCK_ELEMENTS], expected: &[f32], context: &str) {
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert_eq!(
            a.to_bits(),
            e.to_bits(),
            "{context}: element {index} is {a} ({:#010x}), reference is {e} ({:#010x})",
            a.to_bits(),
            e.to_bits()
        );
    }
}

#[test]
fn q4_k_super_blocks_decode_bit_identically_to_ggml() {
    for pattern in PATTERNS {
        let block = read(&format!("q4_K.{pattern}.blocks.bin"));
        assert_eq!(block.len(), Q4_K_BLOCK_BYTES, "{pattern} block length");
        let mut decoded = [0.0; SUPER_BLOCK_ELEMENTS];
        decode_q4_k(&block, &mut decoded);
        assert_bit_identical(
            &decoded,
            &expected(&format!("q4_K.{pattern}.decoded.bin")),
            pattern,
        );
    }
}

#[test]
fn q6_k_super_blocks_decode_bit_identically_to_ggml() {
    for pattern in PATTERNS {
        let block = read(&format!("q6_K.{pattern}.blocks.bin"));
        assert_eq!(block.len(), Q6_K_BLOCK_BYTES, "{pattern} block length");
        let mut decoded = [0.0; SUPER_BLOCK_ELEMENTS];
        decode_q6_k(&block, &mut decoded);
        assert_bit_identical(
            &decoded,
            &expected(&format!("q6_K.{pattern}.decoded.bin")),
            pattern,
        );
    }
}

/// The packed Q4_K scale/min unpacking is the easiest part to get subtly wrong,
/// because only the last four pairs use the shared high bits. These eight
/// (scale, min) pairs are ground truth: each was solved independently from the
/// reference floats and the block's own codes, and every solution is unique.
/// A misaligned unpacking cannot reproduce all sixteen six-bit fields at once.
#[test]
fn q4_k_packed_scales_recover_all_six_bit_fields() {
    let block = read("q4_K.ranged.blocks.bin");
    let packed = &block[4..16];
    let expected_pairs = [
        (45u8, 40u8),
        (63, 63),
        (63, 55),
        (63, 48),
        (54, 61),
        (54, 53),
        (54, 48),
        (46, 17),
    ];
    for (pair, &(scale, min)) in expected_pairs.iter().enumerate() {
        let actual = if pair < 4 {
            (packed[pair] & 63, packed[pair + 4] & 63)
        } else {
            (
                (packed[pair + 4] & 0x0f) | ((packed[pair - 4] >> 6) << 4),
                (packed[pair + 4] >> 4) | ((packed[pair] >> 6) << 4),
            )
        };
        assert_eq!(actual, (scale, min), "packed pair {pair}");
    }
    // The ground truth must actually exercise six bits: a four-bit read could
    // never produce a value above 31, so at least one field must exceed it or
    // this fixture does not distinguish the layouts.
    assert!(
        expected_pairs
            .iter()
            .any(|&(scale, min)| scale > 31 || min > 31),
        "fixture must contain a field wider than four bits"
    );
}

/// Q6_K's sub-block scales are signed. Reading them unsigned does not crash, it
/// silently returns a different number, so assert the sign path is load-bearing:
/// the same code with an unsigned scale must disagree with ggml.
#[test]
fn q6_k_treats_sub_block_scales_as_signed() {
    let block = read("q6_K.ranged.blocks.bin");
    let scales = &block[192..208];
    assert!(
        scales.iter().any(|&byte| (byte as i8) < 0),
        "fixture must contain a negative sub-block scale"
    );
    let reference = expected("q6_K.ranged.decoded.bin");
    let mut decoded = [0.0; SUPER_BLOCK_ELEMENTS];
    decode_q6_k(&block, &mut decoded);
    let d = rci_quant::half_to_f32(u16::from_le_bytes([block[208], block[209]]));

    // Element 0 is scaled by sub-block 0. Recover its code from the verified
    // decode, then recompute with the unsigned reading of that same byte.
    let signed_scale = f32::from(scales[0] as i8);
    assert!(signed_scale < 0.0, "element 0 must use a negative scale");
    let code = decoded[0] / (d * signed_scale);
    let unsigned = d * f32::from(scales[0]) * code;
    assert_eq!(decoded[0].to_bits(), reference[0].to_bits());
    assert_ne!(
        unsigned.to_bits(),
        reference[0].to_bits(),
        "unsigned scale interpretation must disagree with ggml"
    );
}
