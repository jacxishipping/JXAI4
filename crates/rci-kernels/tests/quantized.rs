use rci_kernels::{
    quantized::{self, Fallback, Request, OUTPUT_TILE},
    simd,
};
use rci_quant::{QuantFormat, QuantMatrix};

fn bytes(format: QuantFormat, rows: usize, columns: usize) -> Vec<u8> {
    let mut bytes = vec![0; rows * columns / 32 * format.block_bytes()];
    for (index, block) in bytes.chunks_exact_mut(format.block_bytes()).enumerate() {
        block[..2].copy_from_slice(&[0x00, if index % 2 == 0 { 0x38 } else { 0xb4 }]);
        for (offset, value) in block[2..].iter_mut().enumerate() {
            *value = (index * 37 + offset * 13) as u8;
        }
    }
    bytes
}

#[test]
fn tiled_quantized_matches_scalar_across_tiles_blocks_and_offsets() {
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        for tokens in [0, 1, 3, 4, 7, 16] {
            for rows in [0, 1, 8, 15, 16, 17, 33] {
                for columns in [0, 32, 64, 96] {
                    let storage = bytes(format, rows, columns);
                    let matrix = QuantMatrix::new(format, rows, columns, &storage).unwrap();
                    let input: Vec<f32> = (0..tokens * columns)
                        .map(|index| (index % 19) as f32 / 9. - 1.)
                        .collect();
                    let mut expected = vec![0.; tokens * rows];
                    matrix.gemm(tokens, &input, &mut expected).unwrap();
                    let mut guarded = vec![77.; tokens * rows + 2];
                    let mut workspace =
                        vec![0.; quantized::workspace_elements(tokens, columns).unwrap()];
                    let report = quantized::run(
                        Request::Gemm {
                            weights: &matrix,
                            tokens,
                            input: &input,
                            output: &mut guarded[1..1 + tokens * rows],
                        },
                        &mut workspace,
                        true,
                    )
                    .unwrap();
                    // Accumulation order is kernel-specific: the blocked and GEMV
                    // paths reassociate FP32 sums, so compare using the reduction
                    // error bound from TEST_PLAN.md section 3 rather than demanding
                    // the scalar reference's exact bits. Guards stay bit-exact.
                    let mut decoded = vec![0.; columns];
                    for (index, (actual, reference)) in guarded[1..1 + tokens * rows]
                        .iter()
                        .zip(&expected)
                        .enumerate()
                    {
                        let (token, row) = (index / rows.max(1), index % rows.max(1));
                        matrix.decode_row(row, &mut decoded).unwrap();
                        let sum_abs: f64 = decoded
                            .iter()
                            .zip(&input[token * columns..(token + 1) * columns])
                            .map(|(w, x)| f64::from(w.abs()) * f64::from(x.abs()))
                            .sum();
                        let allowance =
                            4. * columns as f64 * f64::from(f32::EPSILON) * sum_abs + 1e-6;
                        assert!(
                            (f64::from(*actual) - f64::from(*reference)).abs() <= allowance,
                            "{actual} != {reference}, allowance {allowance}"
                        );
                    }
                    assert_eq!(guarded[0], 77.);
                    assert_eq!(guarded[1 + tokens * rows], 77.);
                    // The crossover is structural: the blocked GEMM packs a full
                    // OUTPUT_TILE of rows, so at fewer live tokens it wastes work.
                    if simd::available()
                        && tokens >= OUTPUT_TILE
                        && rows >= 8
                        && columns >= 32
                    {
                        assert!(report.kernel_id.ends_with("gemm_tiled"));
                        assert!(report.fallback.is_none());
                    }
                    if simd::available() && tokens < OUTPUT_TILE && rows >= 8 && columns >= 32 {
                        assert!(report.kernel_id.ends_with("gemv"));
                        assert!(report.fallback.is_none());
                    }
                }
            }
        }
    }
}

#[test]
fn invalid_lengths_do_not_write_and_workspace_falls_back() {
    let storage = bytes(QuantFormat::Q8_0, 16, 32);
    let matrix = QuantMatrix::new(QuantFormat::Q8_0, 16, 32, &storage).unwrap();
    // At OUTPUT_TILE tokens the blocked GEMM is selected and it needs the packed
    // workspace, so an empty workspace must fall back rather than overrun.
    let input = vec![1.; OUTPUT_TILE * 32];
    let mut output = vec![77.; OUTPUT_TILE * 16];
    assert!(
        quantized::run(
            Request::Gemm {
                weights: &matrix,
                tokens: OUTPUT_TILE,
                input: &input[..OUTPUT_TILE * 32 - 1],
                output: &mut output,
            },
            &mut [],
            true
        )
        .is_err()
    );
    assert_eq!(output, vec![77.; OUTPUT_TILE * 16]);
    let report = quantized::run(
        Request::Gemm {
            weights: &matrix,
            tokens: OUTPUT_TILE,
            input: &input,
            output: &mut output,
        },
        &mut [],
        true,
    )
    .unwrap();
    assert_eq!(
        report.fallback,
        Some(if simd::available() {
            Fallback::WorkspaceUnavailable
        } else {
            Fallback::FeatureUnavailable
        })
    );
    let report = quantized::run(
        Request::Gemv {
            weights: &matrix,
            input: &input[..32],
            output: &mut output[..16],
        },
        &mut [],
        false,
    )
    .unwrap();
    assert_eq!(report.fallback, Some(Fallback::ScalarPolicy));
}

#[test]
fn ieee_inputs_preserve_scalar_classification_without_tail_contamination() {
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        let storage = bytes(format, 17, 64);
        let matrix = QuantMatrix::new(format, 17, 64, &storage).unwrap();
        for value in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.] {
            let mut input = vec![1.; 7 * 64];
            input[65] = value;
            let mut expected = vec![0.; 7 * 17];
            matrix.gemm(7, &input, &mut expected).unwrap();
            let mut actual = vec![0.; 7 * 17];
            let mut workspace = vec![0.; quantized::workspace_elements(7, 64).unwrap()];
            quantized::run(
                Request::Gemm {
                    weights: &matrix,
                    tokens: 7,
                    input: &input,
                    output: &mut actual,
                },
                &mut workspace,
                true,
            )
            .unwrap();
            for (left, right) in actual.iter().zip(expected) {
                assert!(left.is_nan() && right.is_nan() || left.to_bits() == right.to_bits());
            }
        }
    }
}

#[test]
fn cancellation_is_observed_between_compressed_tiles_or_scalar_rows() {
    use std::cell::Cell;
    let storage = bytes(QuantFormat::Q8_0, 64, 32);
    let matrix = QuantMatrix::new(QuantFormat::Q8_0, 64, 32, &storage).unwrap();
    let mut output = vec![77.; 4 * 64];
    let mut workspace = vec![0.; quantized::workspace_elements(4, 32).unwrap()];
    let calls = Cell::new(0);
    let result = rci_kernels::registry::KernelRegistry::new().run_quantized_cancellable(
        Request::Gemm {
            weights: &matrix,
            tokens: 4,
            input: &[1.; 128],
            output: &mut output,
        },
        &mut workspace,
        &|| {
            calls.set(calls.get() + 1);
            calls.get() == 3
        },
    );
    assert!(matches!(result, Err(quantized::Error::Cancelled)));
    assert_eq!(calls.get(), 3);
}

/// Direct differential test of the compressed Q8_0 row dot against the scalar
/// decoder. The indirect coverage above sweeps `columns` only up to 96, which
/// cannot expose a width-dependent lane bug, so this exercises one block at every
/// lane position plus widths far above one block.
#[test]
fn q8_row_dot_matches_decoded_reference_at_every_lane_and_wide_width() {
    if !simd::available() {
        return;
    }
    let build = |columns: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let mut payload = vec![0u8; columns / 32 * 34];
        for (index, block) in payload.chunks_exact_mut(34).enumerate() {
            // Vary the FP16 scale across blocks so a scale misread is visible.
            let scale: [u8; 2] = match index % 3 {
                0 => [0x00, 0x38],
                1 => [0x00, 0xb4],
                _ => [0x00, 0x2c],
            };
            block[..2].copy_from_slice(&scale);
            for (offset, value) in block[2..].iter_mut().enumerate() {
                *value = ((index * 37 + offset * 13 + seed) % 251) as u8;
            }
        }
        let activations = (0..columns)
            .map(|index| ((index * 7 + seed) % 23) as f32 / 11. - 1.)
            .collect();
        (payload, activations)
    };
    for columns in [32, 64, 96, 128, 896, 4864] {
        for seed in [0, 5] {
            let (payload, activations) = build(columns, seed);
            let matrix = QuantMatrix::new(QuantFormat::Q8_0, 1, columns, &payload).unwrap();
            let mut decoded = vec![0.; columns];
            matrix.decode_row(0, &mut decoded).unwrap();
            let expected: f64 = decoded
                .iter()
                .zip(&activations)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum();
            let actual = simd::q8_row_dot(&payload, &activations).unwrap();
            let sum_abs: f64 = decoded
                .iter()
                .zip(&activations)
                .map(|(w, x)| f64::from(w.abs()) * f64::from(x.abs()))
                .sum();
            let allowance = 4. * columns as f64 * f64::from(f32::EPSILON) * sum_abs + 1e-6;
            assert!(
                (f64::from(actual) - expected).abs() <= allowance,
                "columns {columns} seed {seed}: {actual} != {expected}, allowance {allowance}"
            );
        }
    }
    // One block, high bit set in exactly one lane at a time, so a lane dropped or
    // double-counted by either backend changes the result.
    for lane in 0..32 {
        let mut payload = vec![0u8; 34];
        payload[..2].copy_from_slice(&[0x00, 0x38]);
        payload[2 + lane] = 0x7f;
        let activations: Vec<f32> = (0..32).map(|index| if index == lane { 2. } else { 0. }).collect();
        let matrix = QuantMatrix::new(QuantFormat::Q8_0, 1, 32, &payload).unwrap();
        let mut decoded = vec![0.; 32];
        matrix.decode_row(0, &mut decoded).unwrap();
        let expected: f64 = decoded.iter().zip(&activations).map(|(w, x)| f64::from(*w) * f64::from(*x)).sum();
        let actual = simd::q8_row_dot(&payload, &activations).unwrap();
        assert!(
            (f64::from(actual) - expected).abs() <= 1e-6 + expected.abs() * 1e-6,
            "lane {lane}: {actual} != {expected}"
        );
    }
}

#[test]
fn q4_row_dot_matches_decoded_reference_at_every_lane_and_wide_width() {
    if !simd::available() {
        return;
    }
    let build = |columns: usize, seed: usize| -> (Vec<u8>, Vec<f32>) {
        let mut payload = vec![0u8; columns / 32 * 18];
        for (index, block) in payload.chunks_exact_mut(18).enumerate() {
            // Vary the FP16 scale across blocks so a scale misread is visible.
            let scale: [u8; 2] = match index % 3 {
                0 => [0x00, 0x38],
                1 => [0x00, 0xb4],
                _ => [0x00, 0x2c],
            };
            block[..2].copy_from_slice(&scale);
            // Vary every nibble independently: a low/high nibble swap or a
            // dropped nibble changes the dot product.
            for (offset, value) in block[2..].iter_mut().enumerate() {
                *value = ((index * 37 + offset * 13 + seed) % 256) as u8;
            }
        }
        let activations = (0..columns)
            .map(|index| ((index * 7 + seed) % 23) as f32 / 11. - 1.)
            .collect();
        (payload, activations)
    };
    for columns in [32, 64, 96, 128, 896, 4864] {
        for seed in [0, 5] {
            let (payload, activations) = build(columns, seed);
            let matrix = QuantMatrix::new(QuantFormat::Q4_0, 1, columns, &payload).unwrap();
            let mut decoded = vec![0.; columns];
            matrix.decode_row(0, &mut decoded).unwrap();
            let expected: f64 = decoded
                .iter()
                .zip(&activations)
                .map(|(w, x)| f64::from(*w) * f64::from(*x))
                .sum();
            let actual = simd::q4_row_dot(&payload, &activations).unwrap();
            let sum_abs: f64 = decoded
                .iter()
                .zip(&activations)
                .map(|(w, x)| f64::from(w.abs()) * f64::from(x.abs()))
                .sum();
            let allowance = 4. * columns as f64 * f64::from(f32::EPSILON) * sum_abs + 1e-6;
            assert!(
                (f64::from(actual) - expected).abs() <= allowance,
                "columns {columns} seed {seed}: {actual} != {expected}, allowance {allowance}"
            );
        }
    }
    // Every one of the 32 quant positions alone, at full magnitude, so a nibble
    // read from the wrong half of the block lands on the wrong activation and
    // fails. Position j and j+16 live in the same byte's two nibble halves.
    for position in 0..32 {
        let mut payload = vec![0u8; 18];
        payload[..2].copy_from_slice(&[0x00, 0x38]);
        let byte = 2 + position % 16;
        let value = 0x0f; // nibble 15 -> decoded +7
        payload[byte] = if position < 16 { value } else { value << 4 };
        let activations: Vec<f32> = (0..32)
            .map(|index| if index == position { 2. } else { 0. })
            .collect();
        let matrix = QuantMatrix::new(QuantFormat::Q4_0, 1, 32, &payload).unwrap();
        let mut decoded = vec![0.; 32];
        matrix.decode_row(0, &mut decoded).unwrap();
        let expected: f64 = decoded
            .iter()
            .zip(&activations)
            .map(|(w, x)| f64::from(*w) * f64::from(*x))
            .sum();
        let actual = simd::q4_row_dot(&payload, &activations).unwrap();
        assert!(
            (f64::from(actual) - expected).abs() <= 1e-6 + expected.abs() * 1e-6,
            "position {position}: {actual} != {expected}"
        );
    }
}
