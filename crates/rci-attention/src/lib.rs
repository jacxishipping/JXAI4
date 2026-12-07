//! Scalar causal MHA/GQA reference over FP32 [tokens, heads, channels] views.
//! Caller-owned row scratch bounds working storage; f64 arithmetic provides an
//! oracle for future optimized implementations. No KV-cache ownership is implied.
#![deny(unsafe_code)]

pub mod blocks;
pub mod cache;
pub mod online;

use rci_tensor::{TensorShape, TensorView, TensorViewMut};

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AttentionError {
    InvalidConfig,
    InvalidShape,
    InvalidHeads,
    PositionOverflow,
    WorkspaceOverflow,
    NoVisibleKey {
        query: usize,
    },
    WorkspaceTooSmall {
        required: usize,
        actual: usize,
    },
    NonFiniteInput {
        operand: &'static str,
        index: [usize; 3],
    },
}
impl std::fmt::Display for AttentionError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidConfig => write!(
                f,
                "attention scale must be finite and positive; context must be nonzero"
            ),
            Self::InvalidShape => write!(
                f,
                "attention requires Q[T,H,D], K[S,G,D], V[S,G,E], output[T,H,E], with positive D and E"
            ),
            Self::InvalidHeads => write!(
                f,
                "positive query heads must be divisible by positive KV heads"
            ),
            Self::WorkspaceOverflow => write!(f, "attention workspace byte count overflows"),
            Self::PositionOverflow => write!(f, "attention position range exceeds context"),
            Self::NoVisibleKey { query } => write!(f, "query {query} has no causally visible key"),
            Self::WorkspaceTooSmall { required, actual } => write!(
                f,
                "attention requires {required} f64 scratch elements, got {actual}"
            ),
            Self::NonFiniteInput { operand, index } => {
                write!(f, "attention {operand}{index:?} is nonfinite")
            }
        }
    }
}
impl std::error::Error for AttentionError {}

/// Contiguous absolute query/key position ranges. Visible keys satisfy
/// key_start + key_index <= query_start + query_index. An optional sliding
/// window also requires query_position - key_position < window. No external
/// mask is used; masking does not evict or rebase stored keys.
#[derive(Debug, Clone, Copy)]
pub struct CausalConfig {
    scale: f32,
    query_start: u32,
    key_start: u32,
    context_length: u32,
    sliding_window: Option<u32>,
}
impl CausalConfig {
    pub fn new(
        scale: f32,
        query_start: u32,
        key_start: u32,
        context_length: u32,
    ) -> Result<Self, AttentionError> {
        if !scale.is_finite() || scale <= 0. || context_length == 0 {
            return Err(AttentionError::InvalidConfig);
        }
        Ok(Self {
            scale,
            query_start,
            key_start,
            context_length,
            sliding_window: None,
        })
    }
    /// Restrict attention to at most `window` absolute positions including
    /// the query itself. Zero is invalid; a window larger than context is valid.
    /// This changes masking only, not cache ownership or capacity.
    pub fn with_sliding_window(mut self, window: u32) -> Result<Self, AttentionError> {
        if window == 0 {
            return Err(AttentionError::InvalidConfig);
        }
        self.sliding_window = Some(window);
        Ok(self)
    }
    pub fn sliding_window(&self) -> Option<u32> {
        self.sliding_window
    }
    pub(crate) fn visible_keys(&self, query: usize, keys: usize) -> std::ops::Range<usize> {
        let position = u64::from(self.query_start) + query as u64;
        let end = usize::try_from(position - u64::from(self.key_start) + 1)
            .unwrap_or(usize::MAX)
            .min(keys);
        let oldest = self
            .sliding_window
            .map_or(0, |w| (position + 1).saturating_sub(u64::from(w)));
        let start =
            usize::try_from(oldest.saturating_sub(u64::from(self.key_start))).unwrap_or(usize::MAX);
        start..end
    }
    pub fn scale(&self) -> f32 {
        self.scale
    }
    pub fn query_start(&self) -> u32 {
        self.query_start
    }
    pub fn key_start(&self) -> u32 {
        self.key_start
    }
    pub fn context_length(&self) -> u32 {
        self.context_length
    }

    /// Validate shapes/positions without touching payloads. Returns required f64
    /// scratch elements (one per key, zero for empty queries).
    pub fn workspace_elements(
        &self,
        q: &TensorShape,
        k: &TensorShape,
        v: &TensorShape,
        out: &TensorShape,
    ) -> Result<usize, AttentionError> {
        let (q, k, v, o) = (
            q.dimensions(),
            k.dimensions(),
            v.dimensions(),
            out.dimensions(),
        );
        if q.len() != 3 || k.len() != 3 || v.len() != 3 || o.len() != 3 {
            return Err(AttentionError::InvalidShape);
        }
        if q[2] == 0
            || v[2] == 0
            || q[2] != k[2]
            || k[0] != v[0]
            || k[1] != v[1]
            || o != [q[0], q[1], v[2]]
        {
            return Err(AttentionError::InvalidShape);
        }
        if q[1] == 0 || k[1] == 0 || q[1] % k[1] != 0 {
            return Err(AttentionError::InvalidHeads);
        }
        range(self.query_start, q[0], self.context_length)?;
        range(self.key_start, k[0], self.context_length)?;
        if q[0] != 0 && (k[0] == 0 || self.query_start < self.key_start) {
            return Err(AttentionError::NoVisibleKey { query: 0 });
        }
        if q[0] != 0 {
            if let Some(window) = self.sliding_window {
                // The last query has the most restrictive lower bound. Find
                // the first empty row without reading input or touching output.
                let last_key = u64::from(self.key_start) + k[0] as u64 - 1;
                let first_missing = last_key + u64::from(window);
                let last_query = u64::from(self.query_start) + q[0] as u64 - 1;
                if last_query >= first_missing {
                    return Err(AttentionError::NoVisibleKey {
                        query: first_missing.saturating_sub(u64::from(self.query_start)) as usize,
                    });
                }
            }
        }
        Ok(if q[0] == 0 { 0 } else { k[0] })
    }
}
fn range(start: u32, length: usize, context: u32) -> Result<(), AttentionError> {
    if start >= context {
        return Err(AttentionError::PositionOverflow);
    }
    if length != 0 {
        let last = u32::try_from(length - 1)
            .ok()
            .and_then(|offset| start.checked_add(offset))
            .ok_or(AttentionError::PositionOverflow)?;
        if last >= context {
            return Err(AttentionError::PositionOverflow);
        }
    }
    Ok(())
}
fn finite(input: &TensorView<'_, f32>, operand: &'static str) -> Result<(), AttentionError> {
    let d = input.metadata().shape().dimensions();
    if d.contains(&0) {
        return Ok(());
    }
    for t in 0..d[0] {
        for h in 0..d[1] {
            for c in 0..d[2] {
                let index = [t, h, c];
                if !input
                    .get(&index)
                    .expect("validated attention index")
                    .is_finite()
                {
                    return Err(AttentionError::NonFiniteInput { operand, index });
                }
            }
        }
    }
    Ok(())
}

/// Overwrite causal attention output. Head h reads KV head h/(H/G).
/// Shape/position/scratch and *all* input values (including masked future keys)
/// are validated before output or scratch writes. Scratch beyond the required
/// prefix is preserved. No allocation, dropout, padding mask or in-place output.
/// Scores use increasing-channel f64 dot sums and max-subtracted exponentials;
/// weighted values use increasing-key f64 sums, then round once to f32.
pub fn causal(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
) -> Result<(), AttentionError> {
    validate(q, k, v, config, workspace.len(), out.metadata().shape())?;
    let qd = q.metadata().shape().dimensions();
    let kd = k.metadata().shape().dimensions();
    let vd = v.metadata().shape().dimensions();
    let group = qd[1] / kd[1];
    for t in 0..qd[0] {
        let visible = config.visible_keys(t, kd[0]);
        for h in 0..qd[1] {
            let kv = h / group;
            let mut maximum = f64::NEG_INFINITY;
            for (offset, score) in workspace[visible.clone()].iter_mut().enumerate() {
                let s = visible.start + offset;
                let mut dot = 0.;
                for c in 0..qd[2] {
                    dot += f64::from(*q.get(&[t, h, c]).unwrap())
                        * f64::from(*k.get(&[s, kv, c]).unwrap());
                }
                *score = dot * f64::from(config.scale);
                maximum = maximum.max(*score);
            }
            let mut denominator = 0.;
            for score in &mut workspace[visible.clone()] {
                *score = (*score - maximum).exp();
                denominator += *score;
            }
            for c in 0..vd[2] {
                let mut sum = 0.;
                for (offset, &weight) in workspace[visible.clone()].iter().enumerate() {
                    let s = visible.start + offset;
                    sum += weight * f64::from(*v.get(&[s, kv, c]).unwrap());
                }
                *out.get_mut(&[t, h, c]).unwrap() = (sum / denominator) as f32;
            }
        }
    }
    Ok(())
}

/// Check a request without modifying output or scratch. Returns required f64
/// scratch elements; shared by direct execution and kernel selection previews.
pub fn validate(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace_len: usize,
    output_shape: &TensorShape,
) -> Result<usize, AttentionError> {
    let required = config.workspace_elements(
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

/// Execute one `(token, head)` pair of a validated causal-attention request.
///
/// Callers that have already run [`validate`] once may fan this across workers
/// instead of re-validating the full K/V payload per token. Scoring, softmax and
/// the weighted value sum match [`causal`] exactly: increasing-channel f64 dots,
/// max-subtracted exponentials, increasing-key f64 weighted sums, one f32
/// rounding at the write.
///
/// # Panics
///
/// Panics if `query >= q.len()/[h,d]` rows, `head >= q.heads`, or `out_row`
/// exceeds the output row count, or if `workspace` is shorter than the visible
/// key count for that query. Callers must pass shapes that [`validate`] accepted.
///
/// `out_row` is the destination row in `out`, which parallel callers lay out as
/// `[row, width]` per worker; `query` and `head` select the source in `q`.
#[allow(clippy::too_many_arguments)]
pub fn causal_row(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
    query: usize,
    head: usize,
    out_row: usize,
) -> Result<(), AttentionError> {
    let qd = q.metadata().shape().dimensions();
    let vd = v.metadata().shape().dimensions();
    if query >= qd[0] || head >= qd[1] || workspace.len() < k.metadata().shape().dimensions()[0] {
        return Err(AttentionError::WorkspaceTooSmall {
            required: k.metadata().shape().dimensions()[0],
            actual: workspace.len(),
        });
    }
    let group = qd[1] / k.metadata().shape().dimensions()[1];
    let kv = head / group;
    let visible = config.visible_keys(query, k.metadata().shape().dimensions()[0]);
    let mut maximum = f64::NEG_INFINITY;
    for (offset, score) in workspace[visible.clone()].iter_mut().enumerate() {
        let s = visible.start + offset;
        let mut dot = 0.;
        for c in 0..qd[2] {
            dot += f64::from(*q.get(&[query, head, c]).expect("validated q index"))
                * f64::from(*k.get(&[s, kv, c]).expect("validated k index"));
        }
        *score = dot * f64::from(config.scale());
        maximum = maximum.max(*score);
    }
    let mut denominator = 0.;
    for score in &mut workspace[visible.clone()] {
        *score = (*score - maximum).exp();
        denominator += *score;
    }
    for c in 0..vd[2] {
        let mut sum = 0.;
        for (offset, &weight) in workspace[visible.clone()].iter().enumerate() {
            let s = visible.start + offset;
            sum += weight * f64::from(*v.get(&[s, kv, c]).expect("validated v index"));
        }
        *out.get_mut(&[out_row, c]).expect("validated out index") = (sum / denominator) as f32;
    }
    Ok(())
}

/// Causal attention fanned across up to `threads` workers by `(token, head)`.
///
/// Each worker owns a disjoint f64 scratch slice of `keys` elements, so the
/// caller must supply `workspace.len() >= keys * threads`; `causal`'s single
/// `keys`-element contract still applies when `threads == 1`. Validation runs
/// once against the full payload, not per row. No allocation occurs here.
///
/// Results are bit-identical to [`causal`]: each `(token, head)` pair performs
/// the same ordered f64 reduction regardless of which worker runs it.
pub fn causal_threaded(
    q: &TensorView<'_, f32>,
    k: &TensorView<'_, f32>,
    v: &TensorView<'_, f32>,
    config: CausalConfig,
    workspace: &mut [f64],
    out: &mut TensorViewMut<'_, f32>,
    threads: usize,
) -> Result<(), AttentionError> {
    let qd = q.metadata().shape().dimensions();
    let keys = k.metadata().shape().dimensions()[0];
    let threads = threads.max(1);
    if threads == 1 {
        return causal(q, k, v, config, workspace, out);
    }
    validate(q, k, v, config, keys, out.metadata().shape())?;
    let scratch = threads
        .checked_mul(keys)
        .ok_or(AttentionError::WorkspaceOverflow)?;
    if workspace.len() < scratch {
        return Err(AttentionError::WorkspaceTooSmall {
            required: scratch,
            actual: workspace.len(),
        });
    }
    let rows = qd[0] * qd[1];
    let workers = threads.min(rows).max(1);
    let rows_per_worker = rows.div_ceil(workers);
    let head_width = v.metadata().shape().dimensions()[2];

    std::thread::scope(|scope| {
        let mut scratch_parts = workspace[..scratch].chunks_mut(keys);
        let out_parts = out
            .as_contiguous_slice_mut()
            .expect("validated attention output is contiguous")
            .chunks_mut(rows_per_worker * head_width);
        let mut failure: Option<AttentionError> = None;
        let mut spawned = Vec::new();
        for (row_start_index, out_chunk) in out_parts.enumerate() {
            let row_start = row_start_index * rows_per_worker;
            if row_start >= rows {
                break;
            }
            let Some(scratch_part) = scratch_parts.next() else {
                break;
            };
            let count = out_chunk.len() / head_width;
            spawned.push(scope.spawn(move || {
                let mut view = TensorViewMut::new(
                    out_chunk,
                    rci_tensor::TensorMetadata::contiguous(
                        rci_tensor::DType::F32,
                        TensorShape::new(&[count, head_width]).expect("bounded row shape"),
                    )
                    .expect("contiguous row metadata"),
                )
                .expect("nonoverlapping row output");
                let local = scratch_part;
                for offset in 0..count {
                    let flat = row_start + offset;
                    let query = flat / qd[1];
                    let head = flat % qd[1];
                    causal_row(q, k, v, config, local, &mut view, query, head, offset)?;
                }
                Ok(())
            }));
        }
        for handle in spawned {
            match handle.join() {
                Ok(Ok(())) => {}
                Ok(Err(error)) => {
                    if failure.is_none() {
                        failure = Some(error);
                    }
                }
                Err(_) => {
                    if failure.is_none() {
                        failure = Some(AttentionError::InvalidShape);
                    }
                }
            }
        }
        if let Some(error) = failure {
            return Err(error);
        }
        Ok(())
    })
}
