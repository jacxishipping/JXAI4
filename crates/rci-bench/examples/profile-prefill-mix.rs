//! Isolate where prefill time goes on the projection shapes that matter.
//!
//! The blocked quantized GEMM loops over output rows in `OUTPUT_TILE` steps.
//! Each step re-reads the whole activation matrix, so at prompt-sized token
//! counts the same activations are streamed hundreds of times. This measures
//! the complete `quantized::run` call per shape, so packing, decode and the
//! SIMD inner loop are all included -- whatever the number is, it is what
//! prefill actually pays.
use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_kernels::{
    quantized::{self, Request},
    simd,
};
use rci_quant::{OwnedQuantMatrix, QuantFormat};
use sha2::{Digest, Sha256};
use std::{
    hint::black_box,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

fn q8_matrix(rows: usize, columns: usize, seed: usize) -> OwnedQuantMatrix {
    let blocks = columns / 32;
    let mut data = Vec::with_capacity(rows * blocks * 34);
    for row in 0..rows {
        for block in 0..blocks {
            // Finite FP16 scale, e.g. 0.03125 = 0x3000 little-endian.
            data.extend_from_slice(&[0x00, 0x30]);
            for lane in 0..32 {
                data.push(((row * 31 + block * 17 + lane + seed) % 255) as u8);
            }
        }
    }
    OwnedQuantMatrix::from_vec(QuantFormat::Q8_0, rows, columns, data, u64::MAX).unwrap()
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    if cfg!(debug_assertions) {
        return Err("use --release: debug timings are meaningless".into());
    }
    if !simd::available() {
        return Err("no AVX2/NEON; nothing to measure".into());
    }
    let mut cases = Vec::new();
    // Qwen2.5-0.5B: hidden 896, ffn 4864, vocab 151936.
    for (name, rows, columns) in [
        ("q/k/v/o 896x896", 896usize, 896usize),
        ("gate/up 4864x896", 4864, 896),
        ("down 896x4864", 896, 4864),
        ("lm_head 151936x896", 151936, 896),
    ] {
        for tokens in [1usize, 16, 64, 128, 256] {
            let weights = q8_matrix(rows, columns, tokens);
            let input: Vec<f32> = (0..tokens * columns)
                .map(|i| ((i * 13 + 7) % 71) as f32 / 37. - 0.5)
                .collect();
            let required = quantized::workspace_elements(tokens, columns).unwrap();
            let mut workspace = vec![0f32; required];
            let mut output = vec![0f32; tokens * rows];
            // One untimed call so the report reflects the same path.
            let view = weights.view();
            let report = quantized::run(
                Request::Gemm {
                    weights: &view,
                    tokens,
                    input: &input,
                    output: &mut output,
                },
                &mut workspace,
                true,
            )?;
            let runs = if rows * columns > 20_000_000 { 3 } else { 20 };
            let mut samples = Vec::with_capacity(runs);
            for _ in 0..runs {
                let started = Instant::now();
                quantized::run(
                    Request::Gemm {
                        weights: &view,
                        tokens,
                        input: black_box(&input),
                        output: &mut output,
                    },
                    &mut workspace,
                    true,
                )?;
                samples.push(started.elapsed().as_nanos());
                black_box(&output);
            }
            samples.sort_unstable();
            let median = samples[samples.len() / 2];
            let flops = 2.0 * tokens as f64 * rows as f64 * columns as f64;
            cases.push(serde_json::json!({
                "shape": name,
                "rows": rows,
                "columns": columns,
                "tokens": tokens,
                "kernel": report.kernel_id,
                "median_ns": median,
                "gflops": flops / median as f64,
            }));
        }
    }
    let mut hash = Sha256::new();
    hash.update(b"prefill-mix");
    let summary = serde_json::json!({
        "schema_version": 1,
        "suite": "prefill_kernel_mix",
        "build": BuildInfo::capture(),
        "environment": Environment::capture(),
        "hardware": HardwareInfo::detect(),
        "generated_unix": SystemTime::now().duration_since(UNIX_EPOCH)?.as_secs(),
        "input_sha256": format!("{:x}", hash.finalize()),
        "cases": cases,
    });
    println!("{}", serde_json::to_string_pretty(&summary)?);
    Ok(())
}
