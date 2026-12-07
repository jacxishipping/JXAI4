//! The block KV cache is the path prefill actually uses: `new_with_blocks`
//! routes staged attention through `attend_staged_with_config` into
//! `online::compute`, not `Request::CausalAttention`. Threading that path is
//! only worth anything if it stays bit-identical to the serial loop, so these
//! tests assert exact equality across thread counts and shapes.
use rci_attention::{
    CausalConfig,
    blocks::{BlockCacheError, BlockKvCache, KvBlockConfig, KvBlockPool},
};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}
fn view<'a>(data: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(d)).unwrap()
}
fn output<'a>(data: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(d)).unwrap()
}

fn make(size: usize, seed: usize) -> Vec<f32> {
    (0..size)
        .map(|i| ((i * 7 + seed) % 29) as f32 / 8. - 1.)
        .collect()
}

struct Fixture {
    pool: KvBlockPool,
    g: usize,
    d: usize,
    e: usize,
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
}

fn fixture(tokens: usize, block_tokens: usize, h: usize, g: usize, d: usize, e: usize) -> Fixture {
    let config =
        KvBlockConfig::new(tokens.div_ceil(block_tokens) + 1, block_tokens, g, d, e).unwrap();
    let pool = KvBlockPool::new(config, config.logical_bytes()).unwrap();
    Fixture {
        pool,
        g,
        d,
        e,
        q: make(tokens * h * d, 1),
        k: make(tokens * g * d, 3),
        v: make(tokens * g * e, 7),
    }
}

impl Fixture {
    fn cache(&self, tokens: usize) -> BlockKvCache {
        let mut cache = self.pool.new_cache(tokens, 0, 512).unwrap();
        let g = self.g;
        cache
            .append(
                0,
                &view(&self.k[..tokens * g * self.d], &[tokens, g, self.d]),
                &view(&self.v[..tokens * g * self.e], &[tokens, g, self.e]),
            )
            .unwrap();
        cache
    }
}

/// Serial and threaded staged attention must agree bit-for-bit.
#[test]
fn threaded_block_attention_is_bit_identical_to_serial() {
    for (h, g) in [(1usize, 1usize), (4, 4), (4, 2), (4, 1), (2, 1)] {
        for tokens in [1usize, 5, 32, 33, 64] {
            for block_tokens in [3usize, 16, 32] {
                let (d, e) = (3usize, 5usize);
                let f = fixture(tokens, block_tokens, h, g, d, e);
                let cache = f.cache(tokens);
                let cfg = CausalConfig::new(0.5, 0, 0, 512).unwrap();
                let q = view(&f.q, &[tokens, h, d]);

                let need = rci_attention::online::workspace_elements(
                    cfg,
                    q.metadata().shape(),
                    &TensorShape::new(&[tokens, g, d]).unwrap(),
                    &TensorShape::new(&[tokens, g, e]).unwrap(),
                    &TensorShape::new(&[tokens, h, e]).unwrap(),
                )
                .unwrap();

                let mut serial_out = vec![0f32; tokens * h * e];
                let mut serial_scratch = vec![0f64; need];
                cache
                    .attend_with_config(
                        &q,
                        cfg,
                        &mut serial_scratch,
                        &mut output(&mut serial_out, &[tokens, h, e]),
                    )
                    .unwrap();

                for threads in [1usize, 2, 3, 4, 8, 16] {
                    let mut threaded_out = vec![0f32; tokens * h * e];
                    let mut scratch = vec![0f64; need * threads.max(1)];
                    cache
                        .attend_with_config_threaded(
                            &q,
                            cfg,
                            &mut scratch,
                            &mut output(&mut threaded_out, &[tokens, h, e]),
                            threads,
                        )
                        .unwrap();
                    assert_eq!(
                        serial_out, threaded_out,
                        "diverged at h={h} g={g} tokens={tokens} block={block_tokens} threads={threads}"
                    );
                }
            }
        }
    }
}

/// Sliding windows change which keys each row may see, so the fan-out must
/// respect the per-row visible range rather than a shared prefix.
#[test]
fn threaded_block_attention_respects_sliding_window() {
    let (tokens, h, g, d, e) = (64usize, 4usize, 2usize, 3usize, 5usize);
    let f = fixture(tokens, 16, h, g, d, e);
    let cache = f.cache(tokens);
    // Window of 8 keys ending at the last token.
    let cfg = CausalConfig::new(0.5, (tokens - 8) as u32, 0, 512).unwrap();
    let q = view(&f.q, &[tokens, h, d]);
    let need = rci_attention::online::workspace_elements(
        cfg,
        q.metadata().shape(),
        &TensorShape::new(&[tokens, g, d]).unwrap(),
        &TensorShape::new(&[tokens, g, e]).unwrap(),
        &TensorShape::new(&[tokens, h, e]).unwrap(),
    )
    .unwrap();

    let mut serial_out = vec![0f32; tokens * h * e];
    cache
        .attend_with_config(
            &q,
            cfg,
            &mut vec![0f64; need],
            &mut output(&mut serial_out, &[tokens, h, e]),
        )
        .unwrap();

    for threads in [2usize, 4, 8] {
        let mut threaded_out = vec![0f32; tokens * h * e];
        let mut scratch = vec![0f64; need * threads];
        cache
            .attend_with_config_threaded(
                &q,
                cfg,
                &mut scratch,
                &mut output(&mut threaded_out, &[tokens, h, e]),
                threads,
            )
            .unwrap();
        assert_eq!(
            serial_out, threaded_out,
            "window diverged at threads={threads}"
        );
    }
}

/// An undersized scratch buffer must be rejected before any output is written.
#[test]
fn threaded_block_attention_rejects_short_scratch_before_writing() {
    let (tokens, h, g, d, e) = (16usize, 4usize, 2usize, 3usize, 5usize);
    let f = fixture(tokens, 16, h, g, d, e);
    let cache = f.cache(tokens);
    let cfg = CausalConfig::new(0.5, 0, 0, 512).unwrap();
    let q = view(&f.q, &[tokens, h, d]);
    let need = rci_attention::online::workspace_elements(
        cfg,
        q.metadata().shape(),
        &TensorShape::new(&[tokens, g, d]).unwrap(),
        &TensorShape::new(&[tokens, g, e]).unwrap(),
        &TensorShape::new(&[tokens, h, e]).unwrap(),
    )
    .unwrap();

    let threads = 4usize;
    let mut out = vec![7f32; tokens * h * e];
    let mut scratch = vec![0f64; need * threads - 1];
    let error = cache
        .attend_with_config_threaded(
            &q,
            cfg,
            &mut scratch,
            &mut output(&mut out, &[tokens, h, e]),
            threads,
        )
        .unwrap_err();
    assert!(
        matches!(
            error,
            BlockCacheError::Cache(rci_attention::cache::CacheError::Attention(
                rci_attention::AttentionError::WorkspaceTooSmall { .. }
            ))
        ),
        "expected WorkspaceTooSmall, got {error:?}"
    );
    assert!(
        out.iter().all(|&x| x == 7.),
        "rejection must not write output"
    );
}

/// More workers than rows must still produce the serial answer.
#[test]
fn threaded_block_attention_handles_excess_workers() {
    let (tokens, h, g, d, e) = (3usize, 2usize, 1usize, 3usize, 5usize);
    let f = fixture(tokens, 1, h, g, d, e);
    let cache = f.cache(tokens);
    let cfg = CausalConfig::new(0.5, 0, 0, 512).unwrap();
    let q = view(&f.q, &[tokens, h, d]);
    let need = rci_attention::online::workspace_elements(
        cfg,
        q.metadata().shape(),
        &TensorShape::new(&[tokens, g, d]).unwrap(),
        &TensorShape::new(&[tokens, g, e]).unwrap(),
        &TensorShape::new(&[tokens, h, e]).unwrap(),
    )
    .unwrap();

    let mut serial_out = vec![0f32; tokens * h * e];
    cache
        .attend_with_config(
            &q,
            cfg,
            &mut vec![0f64; need],
            &mut output(&mut serial_out, &[tokens, h, e]),
        )
        .unwrap();

    let threads = 64usize;
    let mut threaded_out = vec![0f32; tokens * h * e];
    let mut scratch = vec![0f64; need * threads];
    cache
        .attend_with_config_threaded(
            &q,
            cfg,
            &mut scratch,
            &mut output(&mut threaded_out, &[tokens, h, e]),
            threads,
        )
        .unwrap();
    assert_eq!(serial_out, threaded_out);
}
