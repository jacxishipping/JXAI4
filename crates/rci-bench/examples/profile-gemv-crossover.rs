//! Diagnostic: where does the SIMD GEMV stop beating the blocked GEMM?
//!
//! The blocked path packs a full 16-row OUTPUT_TILE, so it is expected to lose
//! at small token counts. This measures both paths at the same shapes so the
//! dispatch guard can be set from data rather than from one observed cliff.
//!
//! Not a qualified benchmark; single-threaded, small sample count.

use rci_kernels::{
    quantized::{self, Request},
    registry::KernelRegistry,
};
use rci_quant::{QuantFormat, QuantMatrix};
use std::{hint::black_box, time::Instant};

fn storage(format: QuantFormat, rows: usize, columns: usize) -> Vec<u8> {
    let mut bytes = vec![0u8; rows * columns / 32 * format.block_bytes()];
    for (index, block) in bytes.chunks_exact_mut(format.block_bytes()).enumerate() {
        block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
        for (offset, value) in block[2..].iter_mut().enumerate() {
            *value = (index * 3 + offset * 7) as u8;
        }
    }
    bytes
}

fn measure(matrix: &QuantMatrix<'_>, tokens: usize, columns: usize, rows: usize) -> (f64, String) {
    let input: Vec<f32> = (0..tokens * columns)
        .map(|index| (index % 23) as f32 / 23. - 0.5)
        .collect();
    let mut output = vec![0.; tokens * rows];
    let mut workspace = vec![0.; quantized::workspace_elements(tokens, columns).unwrap()];
    let registry = KernelRegistry::new();
    let mut samples = Vec::new();
    let mut id = String::new();
    for iteration in 0..9 {
        let started = Instant::now();
        let report = registry
            .run_quantized(
                Request::Gemm {
                    weights: matrix,
                    tokens,
                    input: black_box(&input),
                    output: black_box(&mut output),
                },
                &mut workspace,
            )
            .unwrap();
        let elapsed = started.elapsed().as_secs_f64() * 1e3;
        if iteration >= 4 {
            samples.push(elapsed);
        }
        id = report.kernel_id.to_owned();
    }
    samples.sort_by(|a, b| a.partial_cmp(b).unwrap());
    (samples[samples.len() / 2], id)
}

fn main() {
    // Qwen2.5-0.5B Q8_0 projection shapes.
    let shapes = [
        ("q/k/v/o 896x896", 896usize, 896usize),
        ("gate/up 4864x896", 4864, 896),
        ("down 896x4864", 896, 4864),
        ("lm_head 151936x896", 151936, 896),
    ];
    println!(
        "{:22} {:>7} {:>10} {:>10} {:>8}  {:<20}",
        "projection", "tokens", "ms", "ms/token", "path", "kernel"
    );
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        println!("== {format:?} ==");
        for (name, rows, columns) in shapes {
            let bytes = storage(format, rows, columns);
            let matrix = QuantMatrix::new(format, rows, columns, &bytes).unwrap();
            for tokens in [1usize, 3, 4, 8, 16] {
                let (ms, id) = measure(&matrix, tokens, columns, rows);
                let path = if id.ends_with("gemv") {
                    "gemv"
                } else if id.ends_with("gemm_tiled") {
                    "gemm_tiled"
                } else {
                    "scalar"
                };
                println!(
                    "{name:22} {tokens:>7} {ms:>10.3} {:>10.3} {path:>10}  {id:<20}",
                    ms / tokens as f64
                );
            }
            println!();
        }
    }
}
