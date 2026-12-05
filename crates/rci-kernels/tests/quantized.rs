use rci_kernels::{
    quantized::{self, Fallback, Request},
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
                    assert_eq!(&guarded[1..1 + tokens * rows], expected);
                    assert_eq!(guarded[0], 77.);
                    assert_eq!(guarded[1 + tokens * rows], 77.);
                    if simd::available() && tokens >= 4 && rows >= 8 && columns >= 32 {
                        assert!(report.kernel_id.ends_with("gemm_tiled"));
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
    let input = vec![1.; 128];
    let mut output = vec![77.; 64];
    assert!(
        quantized::run(
            Request::Gemm {
                weights: &matrix,
                tokens: 4,
                input: &input[..127],
                output: &mut output,
            },
            &mut [],
            true
        )
        .is_err()
    );
    assert_eq!(output, vec![77.; 64]);
    let report = quantized::run(
        Request::Gemm {
            weights: &matrix,
            tokens: 4,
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
