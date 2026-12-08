//! GGML K-quant super-block decoding (Q4_K, Q6_K).
//!
//! These layouts are not a widening of the 32-element Q4_0/Q8_0 blocks. A K
//! super-block holds 256 elements whose scales and mins are packed with shared
//! high bits, so a single wrong shift produces output that still looks plausible
//! on smooth data. Every constant and shift below was derived from, and is
//! verified against, blocks written by the pinned ggml library rather than from
//! this crate's own output.
//!
//! This module is deliberately additive: it introduces no new `QuantFormat`
//! variant and therefore changes no existing exhaustive match. Wiring K-quants
//! into the loader is a separate decision that includes the version consequence
//! already recorded for F16 in `docs/API_REVIEW.md`.
//!
//! Layouts, as verified against ggml:
//!
//! Q4_K, 144 bytes per 256 elements:
//!   [0..2)   d     FP16 super-scale
//!   [2..4)   dmin  FP16 super-min
//!   [4..16)  12 bytes packing eight 6-bit scales and eight 6-bit mins
//!   [16..144) 128 bytes, four groups of 32; each byte is two 4-bit codes
//!
//!   Element index = group * 64 + half * 32 + lane, where the low nibble serves
//!   `half == 0` and the high nibble `half == 1`. Crucially the *same* 32 bytes
//!   serve both halves; the second half re-reads them rather than advancing.
//!   Sub-block id = group * 2 + half. Value = d*scale*code - dmin*min.
//!
//! Q6_K, 210 bytes per 256 elements:
//!   [0..128)   ql, low 4 bits of every code
//!   [128..192) qh, the two high bits of every code
//!   [192..208) 16 signed 8-bit sub-block scales
//!   [208..210) d, FP16 super-scale
//!
//!   Two 128-element halves. Within a half, lane l in 0..32 produces four
//!   outputs at offsets 0, 32, 64 and 96. `is_ = l / 16` selects between two
//!   scale positions, and the four outputs use `is_`, `is_ + 2`, `is_ + 4` and
//!   `is_ + 6` respectively. Codes are offset by 32. Value = d*scale*code.

/// Elements in a K super-block.
pub const SUPER_BLOCK_ELEMENTS: usize = 256;
/// Bytes in one Q4_K super-block.
pub const Q4_K_BLOCK_BYTES: usize = 144;
/// Bytes in one Q6_K super-block.
pub const Q6_K_BLOCK_BYTES: usize = 210;

/// The eight packed 6-bit scales and mins of a Q4_K super-block.
///
/// Only the top four pairs share bits: pair `j < 4` takes its low six bits from
/// `packed[j]` and `packed[j + 4]` directly, while `j >= 4` rebuilds six bits from
/// a nibble and the two high bits stored in the corresponding low pair's bytes.
fn q4_k_scale_min(j: usize, packed: &[u8; 12]) -> (u8, u8) {
    if j < 4 {
        (packed[j] & 63, packed[j + 4] & 63)
    } else {
        (
            (packed[j + 4] & 0x0f) | ((packed[j - 4] >> 6) << 4),
            (packed[j + 4] >> 4) | ((packed[j] >> 6) << 4),
        )
    }
}

/// Decode one Q4_K super-block of `Q4_K_BLOCK_BYTES` bytes into 256 values.
///
/// Returns every product exactly as the reference does: `(d * scale) * code`
/// then subtract `dmin * min`. Keeping that grouping matters, because a fused
/// multiply-add changes rounding and would not be bit-identical.
pub fn decode_q4_k(block: &[u8], out: &mut [f32; SUPER_BLOCK_ELEMENTS]) {
    assert_eq!(block.len(), Q4_K_BLOCK_BYTES, "Q4_K block size");
    let d = super::half_to_f32(u16::from_le_bytes([block[0], block[1]]));
    let dmin = super::half_to_f32(u16::from_le_bytes([block[2], block[3]]));
    let mut packed = [0u8; 12];
    packed.copy_from_slice(&block[4..16]);
    let quantized = &block[16..144];
    for group in 0..4 {
        let codes = &quantized[group * 32..(group + 1) * 32];
        for half in 0..2 {
            let (scale, min) = q4_k_scale_min(group * 2 + half, &packed);
            let scaled = d * f32::from(scale);
            let offset = dmin * f32::from(min);
            let base = group * 64 + half * 32;
            for (lane, &byte) in codes.iter().enumerate() {
                let code = if half == 0 { byte & 0x0f } else { byte >> 4 };
                out[base + lane] = scaled * f32::from(code) - offset;
            }
        }
    }
}

/// Decode one Q6_K super-block of `Q6_K_BLOCK_BYTES` bytes into 256 values.
pub fn decode_q6_k(block: &[u8], out: &mut [f32; SUPER_BLOCK_ELEMENTS]) {
    assert_eq!(block.len(), Q6_K_BLOCK_BYTES, "Q6_K block size");
    let d = super::half_to_f32(u16::from_le_bytes([block[208], block[209]]));
    for half in 0..2 {
        let offset = half * 128;
        let low = &block[offset / 2..offset / 2 + 64];
        let high = &block[128 + offset / 4..128 + offset / 4 + 32];
        let scales = &block[192 + half * 8..192 + half * 8 + 8];
        for lane in 0..32 {
            let within = lane / 16;
            // Four outputs share one low byte and one high byte. The high byte
            // supplies two separate 2-bit fields, not a single 4-bit value.
            let code = |low_byte: u8, shift: u32| {
                (i32::from(low_byte) | (i32::from((high[lane] >> shift) & 3) << 4)) - 32
            };
            let first = code(low[lane] & 0x0f, 0);
            let second = code(low[lane + 32] & 0x0f, 2);
            let third = code(low[lane] >> 4, 4);
            let fourth = code(low[lane + 32] >> 4, 6);
            // Scale bytes are signed: a K-quant min correction is a signed
            // choice, and reading them unsigned was a real defect here first.
            let scale = |index: usize| f32::from(scales[index] as i8);
            out[offset + lane] = d * scale(within) * first as f32;
            out[offset + lane + 32] = d * scale(within + 2) * second as f32;
            out[offset + lane + 64] = d * scale(within + 4) * third as f32;
            out[offset + lane + 96] = d * scale(within + 6) * fourth as f32;
        }
    }
}
