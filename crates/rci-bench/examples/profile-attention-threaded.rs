//! Isolate `scalar.f32.causal_attention` at Qwen2.5-0.5B prefill shapes.
//!
//! The end-to-end prefill A/B did not move after threading attention, so this
//! measures the kernel directly instead of inferring its share by subtraction.
//! Shapes mirror the decoder: heads=14, kv_heads=2, head_width=64, and a
//! 256-token chunk against a growing key length.
use rci_attention::{CausalConfig, causal, causal_threaded};
use rci_tensor::{DType, TensorMetadata, TensorShape, TensorView, TensorViewMut};
use std::hint::black_box;
use std::time::Instant;

fn meta(d: &[usize]) -> TensorMetadata {
    TensorMetadata::contiguous(DType::F32, TensorShape::new(d).unwrap()).unwrap()
}

fn data(n: usize, salt: u32) -> Vec<f32> {
    (0..n)
        .map(|i| {
            let x = (i as u32).wrapping_mul(2_654_435_761).wrapping_add(salt);
            ((x >> 9) as f32 / 8_388_608.0) - 0.5
        })
        .collect()
}

fn median(mut v: Vec<f64>) -> f64 {
    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
    v[v.len() / 2]
}

fn main() {
    let (heads, kv_heads, width) = (14usize, 2usize, 64usize);
    let chunk = 256usize;
    println!(
        "{:>6} {:>6} {:>12} {:>12} {:>8}",
        "tokens", "keys", "serial_ms", "threaded_ms", "speedup"
    );
    for keys in [512usize, 1024, 2048] {
        let tokens = chunk.min(keys);
        let q = data(tokens * heads * width, 1);
        let k = data(keys * kv_heads * width, 2);
        let v = data(keys * kv_heads * width, 3);
        let config = CausalConfig::new(
            1. / (width as f32).sqrt(),
            (keys - tokens) as u32,
            0,
            keys as u32,
        )
        .expect("valid config");
        let shape_q = [tokens, heads, width];
        let shape_kv = [keys, kv_heads, width];

        let mut serial_ms = Vec::new();
        let mut out = vec![0f32; tokens * heads * width];
        for _ in 0..3 {
            let mut scratch = vec![0f64; keys];
            let start = Instant::now();
            causal(
                &TensorView::new(&q, meta(&shape_q)).unwrap(),
                &TensorView::new(&k, meta(&shape_kv)).unwrap(),
                &TensorView::new(&v, meta(&shape_kv)).unwrap(),
                config,
                &mut scratch,
                &mut TensorViewMut::new(&mut out, meta(&shape_q)).unwrap(),
            )
            .unwrap();
            serial_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }

        let mut threaded_ms = Vec::new();
        let mut out2 = vec![0f32; tokens * heads * width];
        for _ in 0..3 {
            let mut scratch = vec![0f64; keys * 4];
            let start = Instant::now();
            causal_threaded(
                &TensorView::new(&q, meta(&shape_q)).unwrap(),
                &TensorView::new(&k, meta(&shape_kv)).unwrap(),
                &TensorView::new(&v, meta(&shape_kv)).unwrap(),
                config,
                &mut scratch,
                &mut TensorViewMut::new(&mut out2, meta(&shape_q)).unwrap(),
                4,
            )
            .unwrap();
            threaded_ms.push(start.elapsed().as_secs_f64() * 1e3);
        }

        assert_eq!(out, out2, "threaded diverged at keys={keys}");
        let s = median(serial_ms);
        let t = median(threaded_ms);
        println!(
            "{:>6} {:>6} {:>12.2} {:>10.2} {:>7.2}x",
            tokens,
            keys,
            s,
            t,
            s / t
        );
        black_box(&out);
    }
}
