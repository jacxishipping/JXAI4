//! Prefill and generation throughput for a pinned Qwen2 GGUF.
//!
//! BENCHMARK_PROTOCOL categories B (prefill) and C (generation), on this engine:
//! prefill is one `prefill_chunked` call over the prompt, generation is a
//! single-token `step` loop with greedy argmax. Both are timed with the same
//! prompt, context, threads and budget on every repeat.
//!
//! usage: qwen2-throughput MODEL.gguf TOKEN_IDS_CSV [NEW=8] [CONTEXT=128]
//!        [BUDGET_MIB=2048] [CHUNK=prompt_length] [REPEATS=3] [THREADS=1]
//!
//! TOKEN_IDS_CSV is the exact tokenization of the prompt, produced by
//! qwen2-tokenize, so a comparison pins identical ids on this side. Output is
//! JSON: prefill and decode tokens/second per repeat plus the median.
use rci_runtime::{
    ComputeConfig, ComputeContext,
    decoder::{AttentionBackend, IncrementalDecoder},
    qwen2::{Qwen2LoadOptions, load_qwen2},
};
use std::sync::Arc;
use std::time::Instant;

const USAGE: &str = "usage: qwen2-throughput MODEL.gguf TOKEN_IDS_CSV [NEW=8] [CONTEXT=128] [BUDGET_MIB=2048] [CHUNK=prompt_length] [REPEATS=3] [THREADS=1]";

fn argmax(logits: &[f32]) -> u32 {
    let mut best = 0usize;
    for (i, value) in logits.iter().enumerate() {
        if *value > logits[best] {
            best = i;
        }
    }
    best as u32
}

/// Greedy id from the last row of a `[positions, vocabulary]` logits tensor.
///
/// A flat argmax would be wrong for a multi-token prefill: a maximum in an
/// earlier row yields `row * vocabulary + id`, which is not a token id.
fn argmax_last_row(logits: &[f32], vocabulary: usize) -> u32 {
    let last = &logits[logits.len() - vocabulary..];
    argmax(last)
}

fn median(mut values: Vec<f64>) -> f64 {
    values.sort_by(f64::total_cmp);
    values[values.len() / 2]
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    if !(2..=9).contains(&args.len()) {
        return Err(USAGE.into());
    }
    let prompt: Vec<u32> = args[1]
        .to_str()
        .ok_or("token IDs must be UTF-8")?
        .split(',')
        .filter(|s| !s.is_empty())
        .map(str::parse)
        .collect::<Result<_, _>>()?;
    let number = |index: usize, default: usize| -> Result<usize, Box<dyn std::error::Error>> {
        match args.get(index) {
            None => Ok(default),
            Some(value) => Ok(value
                .to_str()
                .ok_or("numeric arguments must be UTF-8")?
                .parse()?),
        }
    };
    let new_tokens = number(2, 8)?;
    let context = u32::try_from(number(3, 128)?)?;
    let budget = u64::try_from(number(4, 2048)?)?
        .checked_mul(1024 * 1024)
        .ok_or("budget overflow")?;
    let chunk = number(5, prompt.len())?;
    let repeats = number(6, 3)?;
    let threads = number(7, 1)?;
    let attention = match args.get(8).and_then(|a| a.to_str()) {
        None | Some("reference") => AttentionBackend::Reference,
        Some("online") => AttentionBackend::Online,
        Some(other) => {
            return Err(format!("ATTENTION must be reference or online, got {other}").into());
        }
    };
    if repeats == 0 || new_tokens == 0 || prompt.is_empty() {
        return Err("repeats, NEW and the prompt must be non-empty".into());
    }

    let mut reader = std::io::BufReader::new(std::fs::File::open(&args[0])?);
    let loaded = load_qwen2(
        &mut reader,
        &Qwen2LoadOptions {
            max_weight_bytes: budget,
            context_limit: Some(context),
            ..Default::default()
        },
    )?;
    let vocabulary = loaded.weights.config().vocabulary as usize;
    let weights = Arc::new(loaded.weights);

    let mut prefill_rates = Vec::with_capacity(repeats);
    let mut decode_rates = Vec::with_capacity(repeats);
    for _ in 0..repeats {
        // Prefill: one chunked pass over the whole prompt on a fresh cache.
        let mut decoder =
            IncrementalDecoder::new_shared_with_attention(Arc::clone(&weights), budget, attention)?
                .with_compute_context(Arc::new(ComputeContext::new(ComputeConfig {
                    threads,
                    ..Default::default()
                })?))?;
        let start = Instant::now();
        let prefill = decoder.prefill_chunked(&prompt, chunk)?;
        let prefill_seconds = start.elapsed().as_secs_f64();
        prefill_rates.push(prompt.len() as f64 / prefill_seconds);

        // Generation: single-token steps from the prefilled state, greedy.
        let mut last = argmax_last_row(prefill.last.logits.as_slice(), vocabulary);
        drop(prefill);
        let start = Instant::now();
        for _ in 0..new_tokens {
            let out = decoder.step(&[last])?;
            last = argmax(out.logits.as_slice());
        }
        let decode_seconds = start.elapsed().as_secs_f64();
        decode_rates.push(new_tokens as f64 / decode_seconds);
    }

    println!("{{");
    println!("  \"prompt_tokens\": {},", prompt.len());
    println!("  \"new_tokens\": {new_tokens},");
    println!("  \"chunk_tokens\": {chunk},");
    println!("  \"repeats\": {repeats},");
    println!(
        "  \"prefill_tok_s\": {:?},",
        prefill_rates
            .iter()
            .map(|r| (r * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    println!(
        "  \"decode_tok_s\": {:?},",
        decode_rates
            .iter()
            .map(|r| (r * 100.0).round() / 100.0)
            .collect::<Vec<_>>()
    );
    println!("  \"prefill_tok_s_median\": {:.2},", median(prefill_rates));
    println!("  \"decode_tok_s_median\": {:.2}", median(decode_rates));
    println!("}}");
    Ok(())
}
