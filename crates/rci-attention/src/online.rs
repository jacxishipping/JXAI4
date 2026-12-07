//! Tiled causal online softmax with bounded score storage and f64 accumulation.
use crate::{AttentionError, CausalConfig, finite};
use rci_tensor::{TensorShape, TensorView, TensorViewMut};

pub const KEY_TILE: usize = 32;

/// One value accumulator and at most one key tile per query/head, reused across
/// the request. No full score row or matrix. Empty queries require no scratch.
pub fn workspace_elements(
    config: CausalConfig,
    q: &TensorShape,
    k: &TensorShape,
    v: &TensorShape,
    out: &TensorShape,
) -> Result<usize, AttentionError> {
    config.workspace_elements(q, k, v, out)?;
    if q.dimensions()[0] == 0 {
        return Ok(0);
    }
    v.dimensions()[2]
        .checked_add(k.dimensions()[0].min(KEY_TILE))
        .ok_or(AttentionError::WorkspaceOverflow)
}

/// Validate all shapes, absolute positions, scratch and finite inputs, including
/// masked future keys, before writes. Supports validated strided/broadcast views.
pub fn validate(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace_len: usize,
    output_shape: &TensorShape,
) -> Result<usize, AttentionError> {
    let required = workspace_elements(
        config,
        q.metadata().shape(),
        k.metadata().shape(),
        v.metadata().shape(),
        output_shape,
    )?;
    if workspace_len < required {
        return Err(AttentionError::WorkspaceTooSmall {
            required,
            actual: workspace_len,
        });
    }
    finite(q, "q")?;
    finite(k, "k")?;
    finite(v, "v")?;
    Ok(required)
}

/// Output causal MHA/GQA using tile-local maxima and online rescaling of the
/// running denominator/value sum. Dot products and all reductions use f64;
/// rounding order differs from `causal`. Only final outputs round to FP32.
/// No allocation or threading; scratch beyond the required prefix is untouched.
pub fn causal(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), AttentionError> {
    validate(q, k, v, config, workspace.len(), out.metadata().shape())?;
    let kd = k.metadata().shape().dimensions();
    let vd = v.metadata().shape().dimensions();
    let kc = k.as_contiguous_slice();
    let vc = v.as_contiguous_slice();
    compute(
        q,
        Source {
            tokens: kd[0],
            heads: kd[1],
            value_width: vd[2],
            key_row: |s, h| {
                kc.map(|x| {
                    let start = (s * kd[1] + h) * kd[2];
                    &x[start..start + kd[2]]
                })
            },
            value_row: |s, h| {
                vc.map(|x| {
                    let start = (s * vd[1] + h) * vd[2];
                    &x[start..start + vd[2]]
                })
            },
            key: |s, h, c| {
                kc.map_or_else(
                    || *k.get(&[s, h, c]).unwrap(),
                    |x| x[(s * kd[1] + h) * kd[2] + c],
                )
            },
            value: |s, h, c| {
                vc.map_or_else(
                    || *v.get(&[s, h, c]).unwrap(),
                    |x| x[(s * vd[1] + h) * vd[2] + c],
                )
            },
        },
        config,
        workspace,
        out,
    );
    Ok(())
}

/// Internal accessor boundary shared with block-owned K/V. Callers must fully
/// validate shapes, positions, finite values and scratch before entering.
pub(crate) struct Source<K, V, KR, VR> {
    pub tokens: usize,
    pub heads: usize,
    pub value_width: usize,
    pub key_row: KR,
    pub value_row: VR,
    pub key: K,
    pub value: V,
}
pub(crate) fn compute<'a, K, V, KR, VR>(
    q: &TensorView<'_, f32>,
    source: Source<K, V, KR, VR>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
) where
    K: Fn(usize, usize, usize) -> f32,
    V: Fn(usize, usize, usize) -> f32,
    KR: Fn(usize, usize) -> Option<&'a [f32]>,
    VR: Fn(usize, usize) -> Option<&'a [f32]>,
{
    let qd = q.metadata().shape().dimensions();
    if qd[0] == 0 {
        return;
    }
    let required = source.value_width + source.tokens.min(KEY_TILE);
    let (accumulator, scores) = workspace[..required].split_at_mut(source.value_width);
    let group = qd[1] / source.heads;
    let qc = q.as_contiguous_slice();
    for t in 0..qd[0] {
        for h in 0..qd[1] {
            compute_row(
                q,
                &source,
                config,
                qd,
                qc,
                group,
                t,
                h,
                accumulator,
                scores,
                out,
                None,
            );
        }
    }
}

/// One validated `(token, head)` row of the tiled online softmax.
///
/// Split out of [`compute`] so scoped threads can fan rows out without
/// re-validating or re-locking KV storage. Arithmetic order is unchanged, so
/// results are bit-identical to the serial loop.
#[allow(clippy::too_many_arguments)]
fn compute_row<'a, K, V, KR, VR>(
    q: &TensorView<'_, f32>,
    source: &Source<K, V, KR, VR>,
    config: CausalConfig,
    qd: &[usize],
    qc: Option<&[f32]>,
    group: usize,
    t: usize,
    h: usize,
    accumulator: &mut [f64],
    scores: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
    // `Some(row)` writes a worker-local 2-D `[row, width]` view; `None` writes
    // the caller's 3-D `[t, h, c]` view, which may be strided or padded.
    out_row: Option<usize>,
) where
    K: Fn(usize, usize, usize) -> f32,
    V: Fn(usize, usize, usize) -> f32,
    KR: Fn(usize, usize) -> Option<&'a [f32]>,
    VR: Fn(usize, usize) -> Option<&'a [f32]>,
{
    let kv = h / group;
    let visible = config.visible_keys(t, source.tokens);
    let mut maximum = f64::NEG_INFINITY;
    let mut denominator = 0.;
    accumulator.fill(0.);
    for start in (visible.start..visible.end).step_by(KEY_TILE) {
        let count = (visible.end - start).min(KEY_TILE);
        let mut tile_maximum = f64::NEG_INFINITY;
        for (offset, score) in scores[..count].iter_mut().enumerate() {
            let s = start + offset;
            let row = (source.key_row)(s, kv);
            let mut dot = 0.;
            for c in 0..qd[2] {
                let a = qc.map_or_else(
                    || *q.get(&[t, h, c]).unwrap(),
                    |x| x[(t * qd[1] + h) * qd[2] + c],
                );
                let b = row.map_or_else(|| (source.key)(s, kv, c), |x| x[c]);
                dot += f64::from(a) * f64::from(b);
            }
            *score = dot * f64::from(config.scale());
            tile_maximum = tile_maximum.max(*score);
        }
        let next_maximum = maximum.max(tile_maximum);
        let rescale = (maximum - next_maximum).exp();
        denominator *= rescale;
        for sum in accumulator.iter_mut() {
            *sum *= rescale;
        }
        for (offset, score) in scores[..count].iter().enumerate() {
            let s = start + offset;
            let row = (source.value_row)(s, kv);
            let weight = (*score - next_maximum).exp();
            denominator += weight;
            for (c, sum) in accumulator.iter_mut().enumerate() {
                let value = row.map_or_else(|| (source.value)(s, kv, c), |x| x[c]);
                *sum += weight * f64::from(value);
            }
        }
        maximum = next_maximum;
    }
    for (c, &sum) in accumulator.iter().enumerate() {
        let value = (sum / denominator) as f32;
        match out_row {
            Some(row) => *out.get_mut(&[row, c]).expect("validated row output index") = value,
            None => *out.get_mut(&[t, h, c]).expect("validated output index") = value,
        }
    }
}

/// Fan `(token, head)` rows across up to `threads` scoped workers.
///
/// `workspace` must hold `threads * (value_width + KEY_TILE)`: one accumulator
/// and one score tile per worker, disjoint. Output is bit-identical to
/// [`compute`]; only the row-to-worker assignment changes.
pub(crate) fn compute_threaded<'a, K, V, KR, VR>(
    q: &TensorView<'_, f32>,
    source: Source<K, V, KR, VR>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
    threads: usize,
) where
    K: Fn(usize, usize, usize) -> f32 + Sync,
    V: Fn(usize, usize, usize) -> f32 + Sync,
    KR: Fn(usize, usize) -> Option<&'a [f32]> + Sync,
    VR: Fn(usize, usize) -> Option<&'a [f32]> + Sync,
{
    let qd = q.metadata().shape().dimensions();
    if qd[0] == 0 {
        return;
    }
    let rows = qd[0] * qd[1];
    let threads = threads.max(1).min(rows).max(1);
    if threads <= 1 {
        return compute(q, source, config, workspace, out);
    }
    let per_worker = source.value_width + source.tokens.min(KEY_TILE);
    let group = qd[1] / source.heads;
    let qc = q.as_contiguous_slice();
    let rows_per_worker = rows.div_ceil(threads);
    let width = source.value_width;
    let out_data = out
        .as_contiguous_slice_mut()
        .expect("validated online-attention output is contiguous");

    std::thread::scope(|scope| {
        let mut scratch = workspace.chunks_mut(per_worker);
        let mut out_chunks = out_data.chunks_mut(rows_per_worker * width);
        for (row_start, chunk) in (0..rows).step_by(rows_per_worker).zip(out_chunks.by_ref()) {
            let Some(part) = scratch.next() else { break };
            let (accumulator, scores) = part.split_at_mut(width);
            let source = &source;
            let qd = &qd;
            scope.spawn(move || {
                let count = chunk.len() / width;
                let mut view = TensorViewMut::new(
                    chunk,
                    rci_tensor::TensorMetadata::contiguous(
                        rci_tensor::DType::F32,
                        TensorShape::new(&[count, width]).expect("bounded row shape"),
                    )
                    .expect("contiguous row metadata"),
                )
                .expect("nonoverlapping row output");
                for offset in 0..count {
                    let flat = row_start + offset;
                    let t = flat / qd[1];
                    let h = flat % qd[1];
                    compute_row(
                        q,
                        source,
                        config,
                        qd,
                        qc,
                        group,
                        t,
                        h,
                        accumulator,
                        scores,
                        &mut view,
                        Some(offset),
                    );
                }
            });
        }
    });
}
