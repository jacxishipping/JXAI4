use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_kernels::{
    quantized::{self, Request},
    registry::KernelRegistry,
};
use rci_quant::{QuantFormat, QuantMatrix};
use std::{hint::black_box, time::Instant};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut cases = Vec::new();
    for format in [QuantFormat::Q4_0, QuantFormat::Q8_0] {
        let (tokens, rows, columns) = (64, 256, 256);
        let mut storage = vec![0u8; rows * columns / 32 * format.block_bytes()];
        for (index, block) in storage.chunks_exact_mut(format.block_bytes()).enumerate() {
            block[..2].copy_from_slice(&0x3800u16.to_le_bytes());
            for (offset, value) in block[2..].iter_mut().enumerate() {
                *value = (index * 3 + offset * 7) as u8;
            }
        }
        let matrix = QuantMatrix::new(format, rows, columns, &storage)?;
        let input: Vec<_> = (0..tokens * columns)
            .map(|index| (index % 23) as f32 / 23. - 0.5)
            .collect();
        let mut output = vec![0.; tokens * rows];
        let mut expected = vec![0.; tokens * rows];
        matrix.gemm(tokens, &input, &mut expected)?;
        for (policy, registry) in [
            ("scalar", KernelRegistry::scalar()),
            ("auto", KernelRegistry::new()),
        ] {
            let mut workspace = vec![0.; quantized::workspace_elements(tokens, columns).unwrap()];
            let mut samples = Vec::new();
            let mut last = None;
            for iteration in 0..7 {
                let started = Instant::now();
                let report = registry.run_quantized(
                    Request::Gemm {
                        weights: &matrix,
                        tokens,
                        input: &input,
                        output: &mut output,
                    },
                    &mut workspace,
                )?;
                let elapsed = started.elapsed().as_nanos();
                if output != expected {
                    return Err("quantized output differs from scalar".into());
                }
                black_box(&output);
                if iteration >= 2 {
                    samples.push(elapsed);
                }
                last = Some(report);
            }
            cases.push(serde_json::json!({"policy":policy,"selection":last,"samples_ns":samples,"scalar_exact":true}));
        }
    }
    println!(
        "{}",
        serde_json::to_string_pretty(
            &serde_json::json!({"schema_version":2,"scope":"synthetic_quantized_gemm_not_model_prefill","build":BuildInfo::capture(),"hardware":HardwareInfo::detect(),"environment":Environment::capture(),"cases":cases})
        )?
    );
    Ok(())
}
