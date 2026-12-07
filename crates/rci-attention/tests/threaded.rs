//! `causal_threaded` must reproduce `causal` bit-for-bit.
//!
//! Partitioning `(token, head)` across workers only changes which thread runs a
//! row, never the arithmetic inside it, so every output must compare exactly.
//! A tolerance here would hide a reordered reduction, which ADR-016 forbids.

use rci_attention::{CausalConfig, causal, causal_threaded};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};

fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}

fn view<'a>(data: &'a [f32], d: &[usize]) -> TensorView<'a, f32> {
    TensorView::new(data, meta(d)).unwrap()
}

fn out<'a>(data: &'a mut [f32], d: &[usize]) -> TensorViewMut<'a, f32> {
    TensorViewMut::new(data, meta(d)).unwrap()
}

/// Deterministic non-uniform payload; uniform data would hide a mis-indexed row.
fn fill(n: usize, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt);
            ((x >> 8) as f32 / 16_777_216.0) - 0.5
        })
        .collect()
}

struct Case {
    name: &'static str,
    tokens: usize,
    heads: usize,
    kv_heads: usize,
    width: usize,
    context: u32,
}

/// Reference: single scratch of `keys` elements, one thread.
fn reference(case: &Case) -> Vec<f32> {
    let keys = case.context as usize;
    let q = fill(case.tokens * case.heads * case.width, 1);
    let k = fill(keys * case.kv_heads * case.width, 2);
    let v = fill(keys * case.kv_heads * case.width, 3);
    let config = CausalConfig::new(0.125, 0, 0, case.context).unwrap();
    let mut scratch = vec![0f64; keys];
    let mut result = vec![0f32; case.tokens * case.heads * case.width];
    causal(
        &view(&q, &[case.tokens, case.heads, case.width]),
        &view(&k, &[keys, case.kv_heads, case.width]),
        &view(&v, &[keys, case.kv_heads, case.width]),
        config,
        &mut scratch,
        &mut out(&mut result, &[case.tokens, case.heads, case.width]),
    )
    .expect("reference attention succeeds");
    result
}

fn threaded(case: &Case, threads: usize) -> Vec<f32> {
    let keys = case.context as usize;
    let q = fill(case.tokens * case.heads * case.width, 1);
    let k = fill(keys * case.kv_heads * case.width, 2);
    let v = fill(keys * case.kv_heads * case.width, 3);
    let config = CausalConfig::new(0.125, 0, 0, case.context).unwrap();
    let mut scratch = vec![0f64; keys * threads];
    let mut result = vec![0f32; case.tokens * case.heads * case.width];
    causal_threaded(
        &view(&q, &[case.tokens, case.heads, case.width]),
        &view(&k, &[keys, case.kv_heads, case.width]),
        &view(&v, &[keys, case.kv_heads, case.width]),
        config,
        &mut scratch,
        &mut out(&mut result, &[case.tokens, case.heads, case.width]),
        threads,
    )
    .expect("threaded attention succeeds");
    result
}

fn cases() -> Vec<Case> {
    vec![
        Case {
            name: "mha-single-token",
            tokens: 1,
            heads: 4,
            kv_heads: 4,
            width: 8,
            context: 1,
        },
        Case {
            name: "mha-multi-token",
            tokens: 7,
            heads: 4,
            kv_heads: 4,
            width: 8,
            context: 16,
        },
        // GQA: 4 query heads over 2 KV heads, so group = 2.
        Case {
            name: "gqa-group-two",
            tokens: 5,
            heads: 4,
            kv_heads: 2,
            width: 8,
            context: 12,
        },
        // Deliberately not a multiple of any plausible worker count.
        Case {
            name: "prime-rows",
            tokens: 5,
            heads: 3,
            kv_heads: 1,
            width: 5,
            context: 7,
        },
        Case {
            name: "wide-heads",
            tokens: 3,
            heads: 8,
            kv_heads: 8,
            width: 16,
            context: 20,
        },
    ]
}

#[test]
fn threaded_matches_scalar_exactly_for_every_worker_count() {
    for case in cases() {
        let expected = reference(&case);
        for threads in 1..=8 {
            let actual = threaded(&case, threads);
            assert_eq!(
                actual, expected,
                "case {} with {threads} threads diverged from the scalar reference",
                case.name
            );
        }
    }
}

#[test]
fn worker_count_above_row_count_still_covers_every_row() {
    let case = Case {
        name: "few-rows-many-workers",
        tokens: 2,
        heads: 1,
        kv_heads: 1,
        width: 4,
        context: 6,
    };
    let expected = reference(&case);
    assert_eq!(threaded(&case, 32), expected, "excess workers dropped rows");
}

#[test]
fn sliding_window_partition_matches_scalar() {
    let keys = 10usize;
    let (tokens, heads, kv_heads, width) = (4usize, 2usize, 1usize, 6usize);
    let q = fill(tokens * heads * width, 5);
    let k = fill(keys * kv_heads * width, 6);
    let v = fill(keys * kv_heads * width, 7);
    // query_start = 4 so the final queries slide past the oldest keys.
    let config = CausalConfig::new(0.5, 4, 0, keys as u32)
        .unwrap()
        .with_sliding_window(3)
        .unwrap();

    let mut reference_scratch = vec![0f64; keys];
    let mut expected = vec![0f32; tokens * heads * width];
    causal(
        &view(&q, &[tokens, heads, width]),
        &view(&k, &[keys, kv_heads, width]),
        &view(&v, &[keys, kv_heads, width]),
        config,
        &mut reference_scratch,
        &mut out(&mut expected, &[tokens, heads, width]),
    )
    .unwrap();

    for threads in [2usize, 3, 8] {
        let mut scratch = vec![0f64; keys * threads];
        let mut actual = vec![0f32; tokens * heads * width];
        causal_threaded(
            &view(&q, &[tokens, heads, width]),
            &view(&k, &[keys, kv_heads, width]),
            &view(&v, &[keys, kv_heads, width]),
            config,
            &mut scratch,
            &mut out(&mut actual, &[tokens, heads, width]),
            threads,
        )
        .unwrap();
        assert_eq!(
            actual, expected,
            "sliding window diverged at {threads} threads"
        );
    }
}

#[test]
fn insufficient_scratch_is_rejected_before_writing() {
    let (tokens, heads, kv_heads, width, keys) = (4usize, 2usize, 2usize, 4usize, 8usize);
    let q = fill(tokens * heads * width, 11);
    let k = fill(keys * kv_heads * width, 12);
    let v = fill(keys * kv_heads * width, 13);
    let config = CausalConfig::new(0.25, 0, 0, keys as u32).unwrap();
    // Sentinel that must survive: nothing may be written on rejection.
    let mut result = vec![-99f32; tokens * heads * width];
    let mut scratch = vec![0f64; keys * 2 - 1];
    let error = causal_threaded(
        &view(&q, &[tokens, heads, width]),
        &view(&k, &[keys, kv_heads, width]),
        &view(&v, &[keys, kv_heads, width]),
        config,
        &mut scratch,
        &mut out(&mut result, &[tokens, heads, width]),
        2,
    )
    .expect_err("undersized scratch must be rejected");
    assert!(matches!(
        error,
        rci_attention::AttentionError::WorkspaceTooSmall { .. }
    ));
    assert!(
        result.iter().all(|&value| value == -99.),
        "output was written despite rejection"
    );
}
