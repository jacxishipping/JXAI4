//! Cross-target golden-vector probe for W1.
//!
//! Prints the selected token for a fixed corpus, so the exact same source can be
//! built and run on x86-64 and AArch64 and the two outputs diffed. A test that
//! merely passes on both targets would not show equality; identical output would.
//!
//! Run with `--nocapture` to see the vectors.
use rci_runtime::sampling::{Rng, SamplingPolicy, exp_neg, sample_token};

fn main() {
    let corpus: Vec<Vec<f32>> = vec![
        vec![0.0, 1.0, 2.0, 1.0],
        vec![-4.0, -1.0, 0.0, 0.5, 3.0, -2.0],
        vec![8.0, -8.0],
        vec![0.5; 16],
        (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect(),
        (0..256)
            .map(|i| ((i as f32) * 0.037).rem_euclid(2.0) - 1.0)
            .collect(),
    ];
    let policies = [
        SamplingPolicy::default(),
        SamplingPolicy {
            temperature: 0.7,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            temperature: 1.3,
            top_k: 3,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            temperature: 0.9,
            top_p: 0.8,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            min_p: 0.1,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            temperature: 1.1,
            top_k: 5,
            top_p: 0.9,
            min_p: 0.05,
            repetition_penalty: 1.2,
        },
    ];

    // RNG stream words.
    let mut rng = Rng::new(42, 54);
    print!("rng:");
    for _ in 0..8 {
        print!(" {:08x}", rng.next_u32());
    }
    println!();

    // exp_neg bits, which is where a libm would betray itself.
    print!("exp:");
    let mut x = -0.5f32;
    while x > -20.0 {
        print!(" {:08x}", exp_neg(x).to_bits());
        x -= 0.5;
    }
    println!();

    // Selected tokens.
    for (row, logits) in corpus.iter().enumerate() {
        for (col, policy) in policies.iter().enumerate() {
            print!("tok {row} {col}:");
            for seed in 0..32u64 {
                let (token, kept) = sample_token(logits, *policy, seed, &[]).unwrap();
                print!(" {token}/{kept}");
            }
            println!();
        }
    }
}
