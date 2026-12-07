use rci_bench::{BuildInfo, Environment};
use rci_hardware::HardwareInfo;
use rci_runtime::{decoder::IncrementalDecoder, llama::LlamaLoadOptions, qwen2::load_qwen2};
use sha2::{Digest, Sha256};
use std::{hint::black_box, io::Read, time::Instant};

fn file_hash(path: &std::path::Path) -> Result<String, Box<dyn std::error::Error>> {
    let mut file = std::fs::File::open(path)?;
    let mut digest = Sha256::new();
    let mut buffer = [0; 65536];
    loop {
        let count = file.read(&mut buffer)?;
        if count == 0 {
            break;
        }
        digest.update(&buffer[..count]);
    }
    Ok(format!("{:x}", digest.finalize()))
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args().skip(1).collect();
    if args.len() != 5 {
        return Err(
            "usage: v2-prefill MODEL.gguf CHECKPOINT_ID THREADS last|all auto|scalar".into(),
        );
    }
    let path = std::path::Path::new(&args[0]);
    let threads: usize = args[2].parse()?;
    if !matches!(args[3].as_str(), "last" | "all") || !matches!(args[4].as_str(), "auto" | "scalar")
    {
        return Err("invalid logits mode or kernel policy".into());
    }
    #[cfg(not(feature = "v2"))]
    if threads != 1 || args[4] != "auto" {
        return Err(
            "unchanged v1 baseline supports one thread and its automatic policy only".into(),
        );
    }
    let hash = file_hash(path)?;
    let started = Instant::now();
    let loaded = load_qwen2(
        &mut std::io::BufReader::new(std::fs::File::open(path)?),
        &LlamaLoadOptions {
            max_weight_bytes: 16 * 1024 * 1024 * 1024,
            context_limit: Some(4096),
            ..LlamaLoadOptions::default()
        },
    )?;
    let load_ns = started.elapsed().as_nanos();
    let mut decoder =
        IncrementalDecoder::new_with_blocks(loaded.weights, 48 * 1024 * 1024 * 1024, 256)?;
    #[cfg(feature = "v2")]
    {
        use rci_runtime::{ComputeConfig, ComputeContext, KernelPolicy};
        decoder = decoder.with_compute_context(std::sync::Arc::new(ComputeContext::new(
            ComputeConfig {
                threads,
                kernel_policy: if args[4] == "scalar" {
                    KernelPolicy::Scalar
                } else {
                    KernelPolicy::Auto
                },
                ..ComputeConfig::default()
            },
        )?))?;
    }
    let mut cases = Vec::new();
    for tokens in [512usize, 2048] {
        let pattern = [
            9707u32, 11, 358, 1079, 264, 1602, 315, 279, 1817, 13, 198, 785, 3482, 374, 220, 16,
        ];
        let prompt: Vec<_> = pattern.into_iter().cycle().take(tokens).collect();
        let mut prompt_digest = Sha256::new();
        for token in &prompt {
            prompt_digest.update(token.to_le_bytes());
        }
        let prompt_sha256 = format!("{:x}", prompt_digest.finalize());
        let execute = |decoder: &mut IncrementalDecoder| -> Result<_, Box<dyn std::error::Error>> {
            #[cfg(feature = "v2")]
            let output = decoder.prefill_with_options(
                black_box(&prompt),
                rci_runtime::prefill::PrefillOptions {
                    chunk_tokens: 256,
                    logits: if args[3] == "last" {
                        rci_runtime::decoder::LogitsMode::Last
                    } else {
                        rci_runtime::decoder::LogitsMode::All
                    },
                },
            )?;
            #[cfg(not(feature = "v2"))]
            let output = decoder.prefill_chunked(black_box(&prompt), 256)?;
            Ok(output)
        };
        decoder.reset()?;
        let verified = execute(&mut decoder)?;
        let vocabulary = decoder.config().vocabulary;
        let last = verified.last.logits.as_slice();
        let reference = last[last.len() - vocabulary..].to_vec();
        let mut selected = verified
            .last
            .reports
            .iter()
            .map(|report| report.selected.id.to_owned())
            .collect::<Vec<_>>();
        #[cfg(not(feature = "v2"))]
        for report in &verified.last.quantized_reports {
            selected.push(
                match report.format.gguf_type_id() {
                    2 => "scalar.q4_0.gemm",
                    8 => "scalar.q8_0.gemm",
                    _ => "scalar.bf16.gemm",
                }
                .to_owned(),
            );
        }
        #[cfg(feature = "v2")]
        for report in &verified.last.quantized_reports {
            selected.extend(
                report
                    .kernels
                    .iter()
                    .map(|kernel| kernel.kernel_id.to_owned()),
            );
        }
        selected.sort();
        selected.dedup();
        // Record the width each quantized call actually ran at. `requested_threads`
        // alone cannot distinguish a fast kernel from one the scheduler silently
        // demoted to a single worker, which is what happens for sub-tile widths.
        let mut thread_widths = verified
            .last
            .quantized_reports
            .iter()
            .map(|report| {
                (
                    report.tokens,
                    report.rows,
                    report.requested_threads,
                    report.effective_threads,
                )
            })
            .collect::<Vec<_>>();
        thread_widths.sort_unstable();
        thread_widths.dedup();
        let minimum_effective_threads = thread_widths
            .iter()
            .map(|(_, _, _, effective)| *effective)
            .min()
            .unwrap_or(1);
        let mut maximum_payload = verified.max_step_payload_bytes;
        drop(verified);
        for _ in 0..2 {
            decoder.reset()?;
            let output = execute(&mut decoder)?;
            maximum_payload = maximum_payload.max(output.max_step_payload_bytes);
            drop(output);
        }
        let mut samples = Vec::new();
        for _ in 0..5 {
            decoder.reset()?;
            let started = Instant::now();
            let output = execute(&mut decoder)?;
            let elapsed = started.elapsed().as_nanos();
            maximum_payload = maximum_payload.max(output.max_step_payload_bytes);
            let logits = black_box(output.last.logits.as_slice());
            let row = &logits[logits.len() - vocabulary..];
            if row != reference {
                return Err("reset/repeat logits differ within this binary".into());
            }
            samples.push(elapsed);
            drop(output);
        }
        let mut decode_samples = Vec::new();
        let mut generated_ids = None;
        for _ in 0..3 {
            decoder.reset()?;
            let mut output = execute(&mut decoder)?.last;
            let mut generated = Vec::with_capacity(16);
            let started = Instant::now();
            for _ in 0..16 {
                let logits = output.logits.as_slice();
                let token =
                    rci_runtime::generation::greedy_token(&logits[logits.len() - vocabulary..])?;
                output = decoder.step(&[token])?;
                generated.push(token);
            }
            decode_samples.push(started.elapsed().as_nanos());
            if generated_ids
                .as_ref()
                .is_some_and(|previous| previous != &generated)
            {
                return Err("decode reset/repeat tokens differ".into());
            }
            generated_ids = Some(generated);
        }
        cases.push(serde_json::json!({
            "tokens":tokens, "prompt_ids":prompt, "prompt_sha256":prompt_sha256,
            "samples_ns":samples, "last_logits":reference, "selected_kernel_ids":selected,
            "quantized_thread_widths":thread_widths.iter().map(|(tokens, rows, requested, effective)| serde_json::json!({
                "tokens":tokens, "rows":rows, "requested":requested, "effective":effective
            })).collect::<Vec<_>>(),
            "minimum_effective_threads":minimum_effective_threads,
            "max_step_payload_bytes":maximum_payload,
            "decode_samples_ns":decode_samples, "generated_ids":generated_ids,
        }));
    }
    if hash != file_hash(path)? {
        return Err("model bytes changed during measurement".into());
    }
    println!(
        "{}",
        serde_json::to_string_pretty(&serde_json::json!({
            "schema_version":2, "suite":"v2_prefill", "implementation":if cfg!(feature = "v2") { "v2" } else { "v1" },
            "checkpoint_id":args[1], "model_sha256":hash, "model_file_len":std::fs::metadata(path)?.len(),
            "requested_threads":threads, "logits_mode":args[3], "kernel_policy":args[4],
            "context_tokens":4096, "chunk_tokens":256, "block_tokens":256,
            "warmup_runs":2, "measured_runs":5, "model_load_ns":load_ns,
            "decode_steps":16, "decode_measured_runs":3,
            "harness_sha256":format!("{:x}", Sha256::digest(include_str!("v2-prefill.rs").as_bytes())),
            "timing_scope":"warm_token_ids_to_next_token_logits_including_output_construction_excluding_reset_validation_checksum_drop_load",
            "build":BuildInfo::capture(), "hardware":HardwareInfo::detect(), "environment":Environment::capture(), "cases":cases,
        }))?
    );
    Ok(())
}
