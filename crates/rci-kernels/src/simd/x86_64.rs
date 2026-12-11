//! Private x86_64 intrinsics. All pointers come from validated disjoint slices.
use std::arch::x86_64::*;
const LANES: usize = 8;

// Callers establish CPU usability and exact slice lengths before entry. Loads
// and stores are unaligned; no references outlive this synchronous call.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn binary(a: &[f32], b: &[f32], out: &mut [f32], multiply: bool) {
    // SAFETY: caller supplies equally sized shared inputs and exclusive output;
    // each chunk guard proves LANES readable/writable elements. Unaligned
    // intrinsics accept f32 alignment. Feature detection precedes entry. Slices
    // cannot alias the mutable output in safe Rust and no global state is used.
    unsafe {
        let end = a.len() / LANES * LANES;
        let mut i = 0;
        while i < end {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            let value = if multiply {
                _mm256_mul_ps(av, bv)
            } else {
                _mm256_add_ps(av, bv)
            };
            _mm256_storeu_ps(out.as_mut_ptr().add(i), value);
            i += LANES;
        }
        for i in end..a.len() {
            out[i] = if multiply { a[i] * b[i] } else { a[i] + b[i] };
        }
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn scale(a: &[f32], factor: f32, out: &mut [f32]) {
    // SAFETY: validated equal lengths, exclusive output and runtime feature
    // check are caller preconditions. Chunk guards prove unaligned load/store
    // bounds; no pointers escape and there is no shared mutable state.
    unsafe {
        let end = a.len() / LANES * LANES;
        let factor_v = _mm256_set1_ps(factor);
        let mut i = 0;
        while i < end {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            _mm256_storeu_ps(out.as_mut_ptr().add(i), _mm256_mul_ps(av, factor_v));
            i += LANES;
        }
        for i in end..a.len() {
            out[i] = a[i] * factor;
        }
    }
}
#[target_feature(enable = "avx2")]
pub(super) unsafe fn dot(a: &[f32], b: &[f32]) -> f32 {
    // SAFETY: caller validates equal slice lengths and CPU feature usability.
    // Guarded chunks stay in both allocations; stack lane storage has LANES
    // elements and accepts an unaligned store. Inputs are shared read-only,
    // pointers do not escape, and no global mutable state is accessed.
    unsafe {
        let mut acc = _mm256_setzero_ps();
        let end = a.len() / LANES * LANES;
        let mut i = 0;
        while i < end {
            let av = _mm256_loadu_ps(a.as_ptr().add(i));
            let bv = _mm256_loadu_ps(b.as_ptr().add(i));
            acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
            i += LANES;
        }
        let mut lanes = [0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), acc);
        let mut sum = lanes.into_iter().sum::<f32>();
        for i in end..a.len() {
            sum += a[i] * b[i];
        }
        sum
    }
}
#[target_feature(enable = "avx2")]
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
                let mut acc = _mm256_setzero_ps();
                for p in 0..k {
                    let av = _mm256_set1_ps(a[row * k + p]);
                    let bv = _mm256_loadu_ps(b.as_ptr().add(p * n + col));
                    acc = _mm256_add_ps(acc, _mm256_mul_ps(av, bv));
                }
                _mm256_storeu_ps(out.as_mut_ptr().add(row * n + col), acc);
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

#[target_feature(enable = "avx2")]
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
        let mut c00 = _mm256_loadu_ps(sums.as_ptr());
        let mut c01 = _mm256_loadu_ps(sums.as_ptr().add(LANES));
        let mut c10 = _mm256_loadu_ps(sums.as_ptr().add(2 * LANES));
        let mut c11 = _mm256_loadu_ps(sums.as_ptr().add(3 * LANES));
        let mut c20 = _mm256_loadu_ps(sums.as_ptr().add(4 * LANES));
        let mut c21 = _mm256_loadu_ps(sums.as_ptr().add(5 * LANES));
        let mut c30 = _mm256_loadu_ps(sums.as_ptr().add(6 * LANES));
        let mut c31 = _mm256_loadu_ps(sums.as_ptr().add(7 * LANES));
        for p in 0..tile.depth {
            let b0 = _mm256_loadu_ps(b.as_ptr().add(p * 2 * LANES));
            let b1 = _mm256_loadu_ps(b.as_ptr().add((p * 2 + 1) * LANES));
            if tile.rows > 0 {
                let av = _mm256_set1_ps(a[tile.row * tile.k + tile.start + p]);
                c00 = _mm256_add_ps(c00, _mm256_mul_ps(av, b0));
                c01 = _mm256_add_ps(c01, _mm256_mul_ps(av, b1));
            }
            if tile.rows > 1 {
                let av = _mm256_set1_ps(a[(tile.row + 1) * tile.k + tile.start + p]);
                c10 = _mm256_add_ps(c10, _mm256_mul_ps(av, b0));
                c11 = _mm256_add_ps(c11, _mm256_mul_ps(av, b1));
            }
            if tile.rows > 2 {
                let av = _mm256_set1_ps(a[(tile.row + 2) * tile.k + tile.start + p]);
                c20 = _mm256_add_ps(c20, _mm256_mul_ps(av, b0));
                c21 = _mm256_add_ps(c21, _mm256_mul_ps(av, b1));
            }
            if tile.rows > 3 {
                let av = _mm256_set1_ps(a[(tile.row + 3) * tile.k + tile.start + p]);
                c30 = _mm256_add_ps(c30, _mm256_mul_ps(av, b0));
                c31 = _mm256_add_ps(c31, _mm256_mul_ps(av, b1));
            }
        }
        _mm256_storeu_ps(sums.as_mut_ptr(), c00);
        _mm256_storeu_ps(sums.as_mut_ptr().add(LANES), c01);
        _mm256_storeu_ps(sums.as_mut_ptr().add(2 * LANES), c10);
        _mm256_storeu_ps(sums.as_mut_ptr().add(3 * LANES), c11);
        _mm256_storeu_ps(sums.as_mut_ptr().add(4 * LANES), c20);
        _mm256_storeu_ps(sums.as_mut_ptr().add(5 * LANES), c21);
        _mm256_storeu_ps(sums.as_mut_ptr().add(6 * LANES), c30);
        _mm256_storeu_ps(sums.as_mut_ptr().add(7 * LANES), c31);
    }
}

/// Q8_0 block constants: 32 signed bytes plus one FP16 scale, no padding.
const Q8_BLOCK: usize = 32;
const Q8_BLOCK_BYTES: usize = 34;

/// Dot one compressed Q8_0 row with FP32 activations.
///
/// Arithmetic contract, chosen to stay within SIMD agreement bounds while
/// avoiding 32 wasted decodes per activation vector:
/// - each block's 32 quantized integers are widened exactly to FP32,
/// - the block scale `d` is applied to each widened value before multiplying,
///   exactly as the scalar expression `(q*d)*a` does,
/// - partial sums accumulate in FP32 lane order.
///
/// Only the summation order differs from the scalar reference: lane-wise rather
/// than increasing index. Callers compare within the documented tolerance.
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q8_row_dot(payload: &[u8], activations: &[f32]) -> f32 {
    // SAFETY: caller supplies one validated row payload of whole 34-byte Q8_0
    // blocks and an activation slice of equal element count. Guarded 8-lane
    // chunks provably stay inside both allocations. `_mm256_cvtepi8_epi32`
    // reads exactly 8 bytes. Scale widening is exact and reads 2 bytes. No
    // pointer escapes and no global state is touched.
    unsafe {
        debug_assert!(activations.len() % Q8_BLOCK == 0);
        debug_assert_eq!(payload.len(), activations.len() / Q8_BLOCK * Q8_BLOCK_BYTES);
        let mut total = _mm256_setzero_ps();
        let blocks = activations.len() / Q8_BLOCK;
        for block in 0..blocks {
            let start = block * Q8_BLOCK_BYTES;
            let d =
                rci_quant::half_to_f32(u16::from_le_bytes([payload[start], payload[start + 1]]));
            let scale = _mm256_set1_ps(d);
            let quants = payload.as_ptr().add(start + 2);
            let acts = activations.as_ptr().add(block * Q8_BLOCK);
            for chunk in 0..(Q8_BLOCK / LANES) {
                let q8 = _mm_loadl_epi64(quants.add(chunk * LANES) as *const __m128i);
                let widened = _mm256_cvtepi8_epi32(q8);
                // Scale before multiplying, matching the scalar expression
                // (q*d)*a element for element; only summation order differs.
                let values = _mm256_mul_ps(_mm256_cvtepi32_ps(widened), scale);
                let a = _mm256_loadu_ps(acts.add(chunk * LANES));
                total = _mm256_add_ps(total, _mm256_mul_ps(values, a));
            }
        }
        let mut lanes = [0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), total);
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
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q4_row_dot(payload: &[u8], activations: &[f32]) -> f32 {
    // SAFETY: caller supplies one validated row payload of whole 18-byte Q4_0
    // blocks and an activation slice of equal element count. Each 8-byte load
    // starts at 0 or 8 within the block's 16 payload bytes and reads exactly 8,
    // so no load leaves the block. Activation loads are 8-lane and stay inside
    // the same 32-element block. The 2-byte scale read is exact. No pointer
    // escapes and no global state is touched.
    unsafe {
        debug_assert!(activations.len() % Q4_BLOCK == 0);
        debug_assert_eq!(payload.len(), activations.len() / Q4_BLOCK * Q4_BLOCK_BYTES);
        let mut total = _mm256_setzero_ps();
        let nibbles_mask = _mm_set1_epi8(0x0f);
        let offset = _mm256_set1_epi32(8);
        let blocks = activations.len() / Q4_BLOCK;
        for block in 0..blocks {
            let start = block * Q4_BLOCK_BYTES;
            let d =
                rci_quant::half_to_f32(u16::from_le_bytes([payload[start], payload[start + 1]]));
            let scale = _mm256_set1_ps(d);
            let quants = payload.as_ptr().add(start + 2);
            let acts = activations.as_ptr().add(block * Q4_BLOCK);
            for half in 0..2 {
                let raw = _mm_loadl_epi64(quants.add(half * LANES) as *const __m128i);
                // Low nibbles are values `half*8 .. half*8+8`; high nibbles are
                // the same offsets shifted by 16 within the block's 32 values.
                // Shifting 16-bit lanes by 4 puts each byte's high nibble in its
                // low nibble, so the byte mask keeps the intended value.
                let low = _mm_and_si128(raw, nibbles_mask);
                let high = _mm_and_si128(_mm_srli_epi16(raw, 4), nibbles_mask);
                for (group, nibble) in [low, high].into_iter().enumerate() {
                    let widened = _mm256_cvtepu8_epi32(nibble);
                    let values =
                        _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_sub_epi32(widened, offset)), scale);
                    let a = _mm256_loadu_ps(acts.add(group * 16 + half * LANES));
                    total = _mm256_add_ps(total, _mm256_mul_ps(values, a));
                }
            }
        }
        let mut lanes = [0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), total);
        lanes.into_iter().sum::<f32>()
    }
}

/// Quantize FP32 activations to signed bytes with one scale per 32-block.
///
/// Values are clamped to `[-127, 127]`, never `-128`: the maddubs sign trick
/// cannot represent `-(i8::MIN)`, and the engine's workloads never need that
/// extra step. Returns the integers and the per-block scales.
#[cfg(any(test, feature = "integer-q8-dot"))]
pub(super) fn quantize_activations(activations: &[f32]) -> (Vec<i8>, Vec<f32>) {
    let mut quantized = vec![0i8; activations.len()];
    let mut scales = vec![0f32; activations.len() / Q8_BLOCK];
    for (block, scale) in scales.iter_mut().enumerate() {
        let slice = &activations[block * Q8_BLOCK..(block + 1) * Q8_BLOCK];
        let amax = slice.iter().fold(0f32, |max, value| max.max(value.abs()));
        let d = if amax == 0.0 { 1.0 } else { amax / 127.0 };
        *scale = d;
        for (offset, value) in slice.iter().enumerate() {
            quantized[block * Q8_BLOCK + offset] = (value / d).round().clamp(-127.0, 127.0) as i8;
        }
    }
    (quantized, scales)
}

/// Dot one compressed Q8_0 row with pre-quantized activations.
///
/// Unlike [`q8_row_dot`] this is an approximation: activations are 8-bit, so
/// the result differs from the exact contract by at most
/// `(d_a / 2) * sum |w_i| * d_w` per block. It is the building block for an
/// integer GEMM path; the exact path stays the reference.
#[cfg(any(test, feature = "integer-q8-dot"))]
#[target_feature(enable = "avx2")]
pub(super) unsafe fn q8_row_dot_integer(payload: &[u8], quantized: &[i8], scales: &[f32]) -> f32 {
    // SAFETY: caller supplies whole 34-byte Q8_0 blocks, an equally long
    // quantized activation slice and one scale per block. Each block loads
    // exactly 32 payload bytes and 32 activation bytes. No pointer escapes.
    unsafe {
        debug_assert!(quantized.len() % Q8_BLOCK == 0);
        debug_assert_eq!(scales.len(), quantized.len() / Q8_BLOCK);
        debug_assert_eq!(payload.len(), scales.len() * Q8_BLOCK_BYTES);
        let ones = _mm256_set1_epi16(1);
        let mut total = _mm256_setzero_ps();
        for (block, scale) in scales.iter().enumerate() {
            let start = block * Q8_BLOCK_BYTES;
            let d =
                rci_quant::half_to_f32(u16::from_le_bytes([payload[start], payload[start + 1]]));
            let w = _mm256_loadu_si256(payload.as_ptr().add(start + 2) as *const __m256i);
            let a = _mm256_loadu_si256(quantized.as_ptr().add(block * Q8_BLOCK) as *const __m256i);
            // maddubs multiplies unsigned x signed: |w| * (a * sign(w)) == w * a.
            let aw = _mm256_sign_epi8(w, w);
            let sa = _mm256_sign_epi8(a, w);
            let pairs = _mm256_maddubs_epi16(aw, sa);
            let sums = _mm256_madd_epi16(pairs, ones);
            let combined = _mm256_set1_ps(d * scale);
            total = _mm256_add_ps(total, _mm256_mul_ps(_mm256_cvtepi32_ps(sums), combined));
        }
        let mut lanes = [0f32; LANES];
        _mm256_storeu_ps(lanes.as_mut_ptr(), total);
        lanes.into_iter().sum::<f32>()
    }
}

#[cfg(test)]
mod integer_dot_tests {
    use super::*;

    /// Deterministic Q8_0 payload: 34 bytes per block, f16 scale 0.0625.
    fn payload(blocks: usize, seed: u64) -> Vec<u8> {
        let mut state = seed;
        let mut out = vec![0u8; blocks * Q8_BLOCK_BYTES];
        for block in 0..blocks {
            let start = block * Q8_BLOCK_BYTES;
            out[start] = 0x00;
            out[start + 1] = 0x2c; // f16 0.0625
            for i in 0..Q8_BLOCK {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                out[start + 2 + i] = (state >> 33) as u8;
            }
        }
        out
    }

    fn activations(len: usize, seed: u64) -> Vec<f32> {
        let mut state = seed;
        (0..len)
            .map(|_| {
                state = state.wrapping_mul(6364136223846793005).wrapping_add(1);
                ((state >> 40) as f32 / 128.0) - 1.0
            })
            .collect()
    }

    /// The integer path stays within the documented quantization bound and is
    /// deterministic. The exact path remains the reference.
    #[test]
    fn integer_dot_is_within_the_activation_quantization_bound() {
        if !crate::simd::available() {
            return;
        }
        for seed in [1u64, 7, 42] {
            let payload = payload(8, seed);
            let acts = activations(8 * Q8_BLOCK, seed);
            let (quantized, scales) = quantize_activations(&acts);
            assert!(quantized.iter().all(|q| (-127..=127).contains(q)));
            // SAFETY: whole Q8_0 blocks with an equally long activation slice.
            let exact = unsafe { q8_row_dot(&payload, &acts) };
            // SAFETY: the quantized slice is block-aligned and scales has one
            // entry per block, as the kernel requires.
            let integer = unsafe { q8_row_dot_integer(&payload, &quantized, &scales) };
            // Error bound: per block, |sum w e| <= (d_a/2) * sum |w_i| * d_w.
            let mut bound = 0f64;
            for (block, scale) in scales.iter().enumerate() {
                let start = block * Q8_BLOCK_BYTES;
                let dw = rci_quant::half_to_f32(u16::from_le_bytes([
                    payload[start],
                    payload[start + 1],
                ])) as f64;
                let l1: f64 = payload[start + 2..start + 2 + Q8_BLOCK]
                    .iter()
                    .map(|byte| (*byte as i8 as f64).abs())
                    .sum();
                bound += l1 * dw * *scale as f64 / 2.0;
            }
            let error = (exact as f64 - integer as f64).abs();
            assert!(
                error <= bound * 1.01 + 1e-3,
                "seed {seed}: error {error} exceeds bound {bound}"
            );
        }
    }
}
