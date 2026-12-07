//! Private aarch64 intrinsics. All pointers come from validated disjoint slices.
use std::arch::aarch64::*;
const LANES: usize = 4;

// Callers establish CPU usability and exact slice lengths before entry. Loads
// and stores are unaligned; no references outlive this synchronous call.
#[target_feature(enable = "neon")]
pub(super) unsafe fn binary(a: &[f32], b: &[f32], out: &mut [f32], multiply: bool) {
    // SAFETY: caller supplies equally sized shared inputs and exclusive output;
    // each chunk guard proves LANES readable/writable elements. Unaligned
    // intrinsics accept f32 alignment. Feature detection precedes entry. Slices
    // cannot alias the mutable output in safe Rust and no global state is used.
    unsafe {
        let end = a.len() / LANES * LANES;
        let mut i = 0;
        while i < end {
            let av = vld1q_f32(a.as_ptr().add(i));
            let bv = vld1q_f32(b.as_ptr().add(i));
            let value = if multiply {
                vmulq_f32(av, bv)
            } else {
                vaddq_f32(av, bv)
            };
            vst1q_f32(out.as_mut_ptr().add(i), value);
            i += LANES;
        }
        for i in end..a.len() {
            out[i] = if multiply { a[i] * b[i] } else { a[i] + b[i] };
        }
    }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn scale(a: &[f32], factor: f32, out: &mut [f32]) {
    // SAFETY: validated equal lengths, exclusive output and runtime feature
    // check are caller preconditions. Chunk guards prove unaligned load/store
    // bounds; no pointers escape and there is no shared mutable state.
    unsafe {
        let end = a.len() / LANES * LANES;
        let factor_v = vdupq_n_f32(factor);
        let mut i = 0;
        while i < end {
            let av = vld1q_f32(a.as_ptr().add(i));
            vst1q_f32(out.as_mut_ptr().add(i), vmulq_f32(av, factor_v));
            i += LANES;
        }
        for i in end..a.len() {
            out[i] = a[i] * factor;
        }
    }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: caller validates equal slice lengths and CPU feature usability.
    // Guarded chunks stay in both allocations; stack lane storage has LANES
    // elements and accepts an unaligned store. Inputs are shared read-only,
    // pointers do not escape, and no global mutable state is accessed.
    unsafe {
        let mut acc = vdupq_n_f32(0.);
        let end = a.len() / LANES * LANES;
        let mut i = 0;
        while i < end {
            let av = vld1q_f32(a.as_ptr().add(i));
            let bv = vld1q_f32(b.as_ptr().add(i));
            acc = vaddq_f32(acc, vmulq_f32(av, bv));
            i += LANES;
        }
        let mut lanes = [0f32; LANES];
        vst1q_f32(lanes.as_mut_ptr(), acc);
        let mut sum = lanes.into_iter().sum::<f32>();
        for i in end..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}
#[target_feature(enable = "neon")]
pub(super) unsafe fn gemm(a: &[f32], b: &[f32], out: &mut [f32], m: usize, k: usize, n: usize) {
    // SAFETY: caller checks contiguous [m,k], [k,n], [m,n] views and CPU
    // usability. Their tensor metadata checks all products and slice bounds.
    // Output is exclusively borrowed and disjoint from shared inputs. Column
    // guards prove each unaligned vector load/store lies inside its row; scalar
    // tails use checked indexing. No pointers escape or state is shared.
    unsafe {
        if m == 0 || n == 0 {
            return;
        }
        let end = n / LANES * LANES;
        for row in 0..m {
            let mut col = 0;
            while col < end {
                let mut acc = vdupq_n_f32(0.);
                for p in 0..k {
                    let av = vdupq_n_f32(a[row * k + p]);
                    let bv = vld1q_f32(b.as_ptr().add(p * n + col));
                    acc = vaddq_f32(acc, vmulq_f32(av, bv));
                }
                vst1q_f32(out.as_mut_ptr().add(row * n + col), acc);
                col += LANES;
            }
            for col in end..n {
                let mut sum = 0f32;
                for p in 0..k {
                    sum += a[row * k + p] * b[p * n + col];
                }
                out[row * n + col] = sum;
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn gemm_packed_tile(
    a: &[f32],
    b: &[f32],
    sums: &mut [f32],
    tile: super::PackedTile,
) {
    // SAFETY: the checked wrapper supplies 1..=4 rows, 1..=64 depth,
    // row+rows<=M, start+depth<=K and a validated M*K input. B contains
    // 64*(2*LANES) floats; sums contains 4*(2*LANES) exclusive floats.
    // Each guarded row reads only valid A elements; vector offsets stay in
    // their packed/sum allocations. Unaligned loads/stores accept f32
    // alignment, CPU usability precedes entry, and no pointer escapes.
    unsafe {
        let mut c00 = vld1q_f32(sums.as_ptr());
        let mut c01 = vld1q_f32(sums.as_ptr().add(LANES));
        let mut c10 = vld1q_f32(sums.as_ptr().add(2 * LANES));
        let mut c11 = vld1q_f32(sums.as_ptr().add(3 * LANES));
        let mut c20 = vld1q_f32(sums.as_ptr().add(4 * LANES));
        let mut c21 = vld1q_f32(sums.as_ptr().add(5 * LANES));
        let mut c30 = vld1q_f32(sums.as_ptr().add(6 * LANES));
        let mut c31 = vld1q_f32(sums.as_ptr().add(7 * LANES));
        for p in 0..tile.depth {
            let b0 = vld1q_f32(b.as_ptr().add(p * 2 * LANES));
            let b1 = vld1q_f32(b.as_ptr().add((p * 2 + 1) * LANES));
            if tile.rows > 0 {
                let av = vdupq_n_f32(a[tile.row * tile.k + tile.start + p]);
                c00 = vaddq_f32(c00, vmulq_f32(av, b0));
                c01 = vaddq_f32(c01, vmulq_f32(av, b1));
            }
            if tile.rows > 1 {
                let av = vdupq_n_f32(a[(tile.row + 1) * tile.k + tile.start + p]);
                c10 = vaddq_f32(c10, vmulq_f32(av, b0));
                c11 = vaddq_f32(c11, vmulq_f32(av, b1));
            }
            if tile.rows > 2 {
                let av = vdupq_n_f32(a[(tile.row + 2) * tile.k + tile.start + p]);
                c20 = vaddq_f32(c20, vmulq_f32(av, b0));
                c21 = vaddq_f32(c21, vmulq_f32(av, b1));
            }
            if tile.rows > 3 {
                let av = vdupq_n_f32(a[(tile.row + 3) * tile.k + tile.start + p]);
                c30 = vaddq_f32(c30, vmulq_f32(av, b0));
                c31 = vaddq_f32(c31, vmulq_f32(av, b1));
            }
        }
        vst1q_f32(sums.as_mut_ptr(), c00);
        vst1q_f32(sums.as_mut_ptr().add(LANES), c01);
        vst1q_f32(sums.as_mut_ptr().add(2 * LANES), c10);
        vst1q_f32(sums.as_mut_ptr().add(3 * LANES), c11);
        vst1q_f32(sums.as_mut_ptr().add(4 * LANES), c20);
        vst1q_f32(sums.as_mut_ptr().add(5 * LANES), c21);
        vst1q_f32(sums.as_mut_ptr().add(6 * LANES), c30);
        vst1q_f32(sums.as_mut_ptr().add(7 * LANES), c31);
    }
}

const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// Dot one compressed Q8_0 row with FP32 activations. Same arithmetic contract
/// as the x86_64 backend: exact integer widening, scale applied before multiply
/// like the scalar expression, differing only in summation order.
#[target_feature(enable = "neon")]
pub(super) unsafe fn q8_row_dot(payload: &[u8], activations: &[f32]) -> f32 {
    // SAFETY: caller supplies one validated row payload of whole 34-byte Q8_0
    // blocks and an activation slice of equal element count. The quant loop
    // strides 8 bytes over exactly 32 payload bytes per block (`vld1_s8` reads
    // 8), so no load crosses the block payload; NEON is a 4-lane ISA, so each
    // 8-byte load feeds two 4-lane halves. Activation loads are 4-lane and stay
    // within the same 32-element block. The 2-byte scale read is exact. No
    // pointer escapes and no global state is touched.
    unsafe {
        debug_assert!(activations.len() % Q8_BLOCK == 0);
        debug_assert_eq!(payload.len(), activations.len() / Q8_BLOCK * Q8_BLOCK_BYTES);
        let mut total = vdupq_n_f32(0.);
        let blocks = activations.len() / Q8_BLOCK;
        for block in 0..blocks {
            let start = block * Q8_BLOCK_BYTES;
            let d = rci_quant::half_to_f32(u16::from_le_bytes([
                payload[start],
                payload[start + 1],
            ]));
            let scale = vdupq_n_f32(d);
            let quants = payload.as_ptr().add(start + 2);
            let acts = activations.as_ptr().add(block * Q8_BLOCK);
            // Eight 4-lane groups cover a 32-value block. Reading 8 bytes at a
            // time keeps every load inside the block payload, which the earlier
            // 4-element stride did not: it loaded 8 bytes at offset 28.
            for chunk in 0..(Q8_BLOCK / 8) {
                let narrow = vld1_s8(quants.add(chunk * 8) as *const i8);
                let widened = vmovl_s8(narrow);
                // Scale before multiplying, matching the scalar expression.
                let lo = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_low_s16(widened))), scale);
                let hi = vmulq_f32(vcvtq_f32_s32(vmovl_s16(vget_high_s16(widened))), scale);
                let a_lo = vld1q_f32(acts.add(chunk * 8));
                let a_hi = vld1q_f32(acts.add(chunk * 8 + LANES));
                total = vaddq_f32(total, vmulq_f32(lo, a_lo));
                total = vaddq_f32(total, vmulq_f32(hi, a_hi));
            }
        }
        let mut lanes = [0f32; LANES];
        vst1q_f32(lanes.as_mut_ptr(), total);
        lanes.into_iter().sum::<f32>()
    }
}

const Q4_BLOCK: usize = 32;
const Q4_BLOCK_BYTES: usize = 18;

/// Dot one compressed Q4_0 row with FP32 activations.
///
/// Q4_0 packs 32 values into 16 payload bytes: nibble `j & 15` is value `j` and
/// nibble `j >> 4` is value `j + 16`, both offset by 8. A block is 18 bytes
/// (2-byte FP16 scale plus 16 payload bytes). The arithmetic contract matches
/// the Q8_0 GEMV and the scalar reference: exact integer widening, scale
/// applied before the activation multiply, differing only in summation order.
#[target_feature(enable = "neon")]
pub(super) unsafe fn q4_row_dot(payload: &[u8], activations: &[f32]) -> f32 {
    // SAFETY: caller supplies one validated row payload of whole 18-byte Q4_0
    // blocks and an activation slice of equal element count. `vld1_u8` reads 8
    // bytes at offsets 0 and 8 of the block's 16 payload bytes, so the union of
    // both loads is exactly the payload and neither crosses it. Activation
    // loads are 4-lane and stay inside the same 32-element block. The 2-byte
    // scale read is exact. No pointer escapes, no global state touched.
    unsafe {
        debug_assert!(activations.len() % Q4_BLOCK == 0);
        debug_assert_eq!(payload.len(), activations.len() / Q4_BLOCK * Q4_BLOCK_BYTES);
        let mut total = vdupq_n_f32(0.);
        // Nibbles are unsigned 0..=15; subtracting 8 in FP32 is exact for every
        // value and matches the scalar `(nibble - 8)` integer subtraction.
        let eight = vdupq_n_f32(8.);
        let mask = vdup_n_u8(0x0f);
        let blocks = activations.len() / Q4_BLOCK;
        for block in 0..blocks {
            let start = block * Q4_BLOCK_BYTES;
            let d = rci_quant::half_to_f32(u16::from_le_bytes([
                payload[start],
                payload[start + 1],
            ]));
            let scale = vdupq_n_f32(d);
            let quants = payload.as_ptr().add(start + 2);
            let acts = activations.as_ptr().add(block * Q4_BLOCK);
            for half in 0..2 {
                let raw = vld1_u8(quants.add(half * 8));
                let low = vand_u8(raw, mask);
                let high = vshr_n_u8::<4>(raw);
                // `group` 0 is the low nibble (values 0..16 of the block) and 1
                // the high nibble (values 16..32); `half` selects the 8 values
                // that the 8-byte load covered.
                for (group, nibbles) in [low, high].into_iter().enumerate() {
                    let wide = vmovl_u8(nibbles);
                    let offset = group * 16 + half * 8;
                    let lo = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide))), eight);
                    let hi = vsubq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(wide))), eight);
                    let a_lo = vld1q_f32(acts.add(offset));
                    let a_hi = vld1q_f32(acts.add(offset + LANES));
                    total = vaddq_f32(total, vmulq_f32(vmulq_f32(lo, scale), a_lo));
                    total = vaddq_f32(total, vmulq_f32(vmulq_f32(hi, scale), a_hi));
                }
            }
        }
        let mut lanes = [0f32; LANES];
        vst1q_f32(lanes.as_mut_ptr(), total);
        lanes.into_iter().sum::<f32>()
    }
}
