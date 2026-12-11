use crate::{KernelError, registry::Request as FloatRequest, simd};
use rci_quant::{QuantError, QuantFormat, QuantMatrix};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
use serde::Serialize;

pub const OUTPUT_TILE: usize = 16;

/// Extensible: annotated `#[non_exhaustive]` because runtime capabilities and backends grow as support is added.
/// See `docs/API_POLICY.md` enum-extensibility rule.
#[non_exhaustive]
pub enum Request<'a, 'data> {
    Gemm {
        weights: &'a QuantMatrix<'data>,
        tokens: usize,
        input: &'a [f32],
        output: &'a mut [f32],
    },
    Gemv {
        weights: &'a QuantMatrix<'data>,
        input: &'a [f32],
        output: &'a mut [f32],
    },
}

/// Extensible: annotated `#[non_exhaustive]` because runtime capabilities and backends grow as support is added.
/// See `docs/API_POLICY.md` enum-extensibility rule.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize)]
#[serde(rename_all = "snake_case")]
#[non_exhaustive]
pub enum Fallback {
    ScalarPolicy,
    FeatureUnavailable,
    SmallWorkload,
    StorageFormat,
    WorkspaceUnavailable,
}

#[derive(Debug, Clone, Serialize)]
pub struct SelectionReport {
    pub kernel_id: &'static str,
    pub gguf_type_id: u32,
    pub tokens: usize,
    pub rows: usize,
    pub columns: usize,
    pub workspace_bytes: usize,
    pub stack_payload_bytes: usize,
    pub fallback: Option<Fallback>,
}

#[derive(Debug)]
pub enum Error {
    Cancelled,
    Quant(QuantError),
    Kernel(KernelError),
    Tensor(rci_tensor::TensorError),
}
impl std::fmt::Display for Error {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Cancelled => formatter.write_str("quantized operation cancelled"),
            Self::Quant(error) => error.fmt(formatter),
            Self::Kernel(error) => error.fmt(formatter),
            Self::Tensor(error) => error.fmt(formatter),
        }
    }
}
impl std::error::Error for Error {}
impl From<QuantError> for Error {
    fn from(error: QuantError) -> Self {
        Self::Quant(error)
    }
}
impl From<KernelError> for Error {
    fn from(error: KernelError) -> Self {
        Self::Kernel(error)
    }
}
impl From<rci_tensor::TensorError> for Error {
    fn from(error: rci_tensor::TensorError) -> Self {
        Self::Tensor(error)
    }
}

pub fn workspace_elements(tokens: usize, columns: usize) -> Option<usize> {
    columns.checked_add(tokens)?.checked_mul(OUTPUT_TILE)
}

fn metadata(dimensions: &[usize]) -> Result<TensorMetadata, rci_tensor::TensorError> {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(dimensions)?)
}

pub fn run(
    request: Request<'_, '_>,
    workspace: &mut [f32],
    optimized: bool,
) -> Result<SelectionReport, Error> {
    run_with_capabilities(request, workspace, optimized, true, &|| false)
}

pub(crate) fn run_with_capabilities(
    request: Request<'_, '_>,
    workspace: &mut [f32],
    optimized: bool,
    feature_usable: bool,
    cancelled: &dyn Fn() -> bool,
) -> Result<SelectionReport, Error> {
    let (weights, tokens, input, output) = match request {
        Request::Gemm {
            weights,
            tokens,
            input,
            output,
        } => (weights, tokens, input, output),
        Request::Gemv {
            weights,
            input,
            output,
        } => (weights, 1, input, output),
    };
    let columns = weights.columns();
    let rows = weights.rows();
    let expected_input = tokens.checked_mul(columns).ok_or(QuantError::Overflow)?;
    let expected_output = tokens.checked_mul(rows).ok_or(QuantError::Overflow)?;
    if input.len() != expected_input {
        return Err(QuantError::Length {
            expected: expected_input,
            actual: input.len(),
        }
        .into());
    }
    if output.len() != expected_output {
        return Err(QuantError::Length {
            expected: expected_output,
            actual: output.len(),
        }
        .into());
    }
    let required = workspace_elements(tokens, columns).ok_or(QuantError::Overflow)?;
    // Sub-tile token counts take the dedicated SIMD GEMV. The blocked GEMM packs
    // a full OUTPUT_TILE of rows regardless of how many are live, so below that
    // width it does proportionally wasted work: at one token it packs 16x the
    // rows it needs. Measured on the Qwen2.5-0.5B projection shapes, the GEMV
    // stays ahead of the blocked GEMM through 12 tokens and the two cross at
    // 16, which is exactly OUTPUT_TILE — the point where no rows are wasted.
    // So the crossover is structural, not empirical, and the guard is that
    // boundary rather than a tuned constant.
    let gemv_eligible = optimized
        && tokens < OUTPUT_TILE
        && matches!(weights.format(), QuantFormat::Q4_0 | QuantFormat::Q8_0)
        && rows >= 8
        && columns >= 32;
    let fallback = if !optimized {
        Some(Fallback::ScalarPolicy)
    } else if weights.format().is_scalar_float() {
        // F16 and BF16 retain one element per two bytes with no block scale, so
        // there is no gathered-block SIMD path to select. Reported as a storage
        // limitation, distinct from a missing CPU feature.
        Some(Fallback::StorageFormat)
    } else if !feature_usable || !simd::available() {
        // Report the missing feature even for small shapes: it is the reason the
        // vector path is unreachable at any size, and it would otherwise be
        // masked by SmallWorkload whenever the token count is under the tile.
        Some(Fallback::FeatureUnavailable)
    } else if gemv_eligible {
        None
    } else if tokens < OUTPUT_TILE || rows < 8 || columns < 32 {
        Some(Fallback::SmallWorkload)
    } else if workspace.len() < required {
        Some(Fallback::WorkspaceUnavailable)
    } else {
        None
    };
    let scalar_id = match weights.format() {
        QuantFormat::Q4_0 => "scalar.q4_0.gemm",
        QuantFormat::Q8_0 => "scalar.q8_0.gemm",
        QuantFormat::F16 => "scalar.f16.gemm",
        QuantFormat::BF16 => "scalar.bf16.gemm",
        // QuantFormat is non-exhaustive. A format this kernel has no scalar
        // identifier for must fail closed; returning a plausible kernel id
        // would report unsupported work as successful selection.
        other => return Err(QuantError::UnsupportedType(other.gguf_type_id()).into()),
    };
    let mut report = SelectionReport {
        kernel_id: scalar_id,
        gguf_type_id: weights.format().gguf_type_id(),
        tokens,
        rows,
        columns,
        workspace_bytes: 0,
        stack_payload_bytes: 0,
        fallback,
    };
    if fallback.is_some() {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        if rows == 0 {
            weights.gemm(tokens, input, output)?;
        } else {
            for (token, row) in output.chunks_exact_mut(rows).enumerate() {
                if cancelled() {
                    return Err(Error::Cancelled);
                }
                weights.gemv(&input[token * columns..(token + 1) * columns], row)?;
            }
        }
        return Ok(report);
    }
    if gemv_eligible {
        // Below OUTPUT_TILE tokens: one compressed pass over the weights per
        // token. Packing a full OUTPUT_TILE of rows here would cost
        // proportionally more than the arithmetic actually required.
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let is_q4 = weights.format() == QuantFormat::Q4_0;
        for token in 0..tokens {
            let activations = &input[token * columns..(token + 1) * columns];
            let row_out = &mut output[token * rows..(token + 1) * rows];
            // Opt-in integer path: the activations are quantized once per token
            // and reused across every row. Exact arithmetic remains the default.
            #[cfg(all(feature = "integer-q8-dot", target_arch = "x86_64"))]
            let integer = if is_q4 {
                None
            } else {
                Some(simd::quantize_activations(activations))
            };
            for (row, value) in row_out.iter_mut().enumerate() {
                if cancelled() {
                    return Err(Error::Cancelled);
                }
                let payload = weights.row_payload(row)?;
                *value = if is_q4 {
                    simd::q4_row_dot(payload, activations)?
                } else {
                    #[cfg(all(feature = "integer-q8-dot", target_arch = "x86_64"))]
                    match &integer {
                        Some((quantized, scales)) => {
                            simd::q8_row_dot_integer(payload, quantized, scales)?
                        }
                        None => simd::q8_row_dot(payload, activations)?,
                    }
                    #[cfg(not(all(feature = "integer-q8-dot", target_arch = "x86_64")))]
                    {
                        simd::q8_row_dot(payload, activations)?
                    }
                };
            }
        }
        // Report the id from the same place dispatch chooses the backend.
        report.kernel_id = if is_q4 {
            simd::q4_row_dot_id().unwrap_or(scalar_id)
        } else {
            #[cfg(all(feature = "integer-q8-dot", target_arch = "x86_64"))]
            {
                "avx2.q8_0.gemv_int"
            }
            #[cfg(not(all(feature = "integer-q8-dot", target_arch = "x86_64")))]
            {
                simd::q8_row_dot_id().unwrap_or(scalar_id)
            }
        };
        report.workspace_bytes = 0;
        report.stack_payload_bytes = 0;
        return Ok(report);
    }
    let (packed, tile_output) = workspace[..required].split_at_mut(columns * OUTPUT_TILE);
    let input_view = TensorView::new(input, metadata(&[tokens, columns])?)?;
    let mut decoded = [0.; 32];
    for start_row in (0..rows).step_by(OUTPUT_TILE) {
        if cancelled() {
            return Err(Error::Cancelled);
        }
        let tile_rows = (rows - start_row).min(OUTPUT_TILE);
        for local_row in 0..tile_rows {
            for block in 0..columns / 32 {
                weights.decode_block(start_row + local_row, block, &mut decoded)?;
                for (element, &value) in decoded.iter().enumerate() {
                    packed[(block * 32 + element) * tile_rows + local_row] = value;
                }
            }
        }
        let packed_view = TensorView::new(
            &packed[..columns * tile_rows],
            metadata(&[columns, tile_rows])?,
        )?;
        let mut output_view = TensorViewMut::new(
            &mut tile_output[..tokens * tile_rows],
            metadata(&[tokens, tile_rows])?,
        )?;
        simd::run_packed(FloatRequest::Gemm {
            a: &input_view,
            b: &packed_view,
            out: &mut output_view,
        })?;
        for token in 0..tokens {
            output[token * rows + start_row..token * rows + start_row + tile_rows]
                .copy_from_slice(&tile_output[token * tile_rows..(token + 1) * tile_rows]);
        }
    }
    report.kernel_id = match (cfg!(target_arch = "x86_64"), weights.format()) {
        (true, QuantFormat::Q4_0) => "avx2.q4_0.gemm_tiled",
        (true, _) => "avx2.q8_0.gemm_tiled",
        (false, QuantFormat::Q4_0) => "neon.q4_0.gemm_tiled",
        (false, _) => "neon.q8_0.gemm_tiled",
    };
    report.workspace_bytes = required * std::mem::size_of::<f32>();
    report.stack_payload_bytes = simd::PACKED_STACK_BYTES + 32 * std::mem::size_of::<f32>();
    Ok(report)
}
