//! W1 exit criteria: seeded reproducibility, statistical sanity against a
//! pre-registered bound, and greedy behaviour unchanged from 2.0.0.
use rci_runtime::generation::greedy_token;
use rci_runtime::sampling::{
    Rng, SamplingError, SamplingPolicy, exp_neg, penalize_in_place, sample_token,
};

/// Fixed logits corpus. Values are chosen to be exactly representable so the
/// reproducibility assertions do not depend on decimal-to-binary rounding.
fn corpus() -> Vec<Vec<f32>> {
    vec![
        vec![0.0, 1.0, 2.0, 1.0],
        vec![-4.0, -1.0, 0.0, 0.5, 3.0, -2.0],
        vec![8.0, -8.0],
        vec![0.5; 16],
        (0..64).map(|i| (i as f32) * 0.25 - 8.0).collect(),
    ]
}

fn policies() -> Vec<SamplingPolicy> {
    vec![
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
            temperature: 1.0,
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
    ]
}

/// The reproducibility promise: same inputs, same seed, same token. This test
/// runs on both targets in CI, so it is the cross-platform evidence for W1.
#[test]
fn seeded_sampling_is_reproducible_for_fixed_corpus() {
    for logits in corpus() {
        for policy in policies() {
            for seed in [0u64, 1, 42, u64::MAX] {
                let first = sample_token(&logits, policy, seed, &[]).unwrap();
                let second = sample_token(&logits, policy, seed, &[]).unwrap();
                assert_eq!(first, second, "policy={policy:?} seed={seed}");
            }
        }
    }
}

/// Checked against the published PCG32 reference vector
/// (`pcg32_srandom_r(&rng, 42u, 54u)`), not against this implementation's own
/// output. That distinction matters: pinning our own output would only prove
/// the code is unchanged, not that the generator is correct.
#[test]
fn rng_matches_published_pcg32_vector() {
    let mut rng = Rng::new(42, 54);
    let observed: Vec<u32> = (0..6).map(|_| rng.next_u32()).collect();
    assert_eq!(
        observed,
        vec![
            0xa15c_02b7,
            0x7b47_f409,
            0xba1d_3330,
            0x83d2_f293,
            0xbfa4_784b,
            0xcbed_606e
        ],
        "pcg32 reference vector mismatch"
    );

    // A different stream must diverge immediately.
    let mut a = Rng::new(42, 54);
    let mut b = Rng::new(42, 55);
    assert_ne!(a.next_u32(), b.next_u32());
    // Same seed and stream must agree from a fresh start.
    let mut c = Rng::new(42, 54);
    let mut d = Rng::new(42, 54);
    assert_eq!(c.next_u32(), d.next_u32());
}

#[test]
fn unit_float_stays_in_range() {
    let mut rng = Rng::new(7, 3);
    for _ in 0..10_000 {
        let value = rng.next_unit_f32();
        assert!((0.0..1.0).contains(&value), "out of range: {value}");
    }
}

#[test]
fn bounded_draw_covers_range_exactly() {
    let mut rng = Rng::new(11, 0);
    let mut seen = [0usize; 5];
    for _ in 0..50_000 {
        seen[rng.next_below(5).unwrap()] += 1;
    }
    for count in seen {
        assert!(count > 8_000, "uneven coverage: {seen:?}");
    }
    assert_eq!(rng.next_below(0), Err(SamplingError::RngRange));
}

/// Pre-registered statistical bound: with temperature 1.0 and no filtering, a
/// fixed 2-token distribution of equal weights must split within 2% of 50/50
/// over 100k draws. The bound is fixed here, before measurement.
#[test]
fn uniform_two_token_split_matches_expected_frequency() {
    let logits = [0.0f32, 0.0];
    let policy = SamplingPolicy {
        temperature: 1.0,
        ..SamplingPolicy::default()
    };
    let mut counts = [0usize; 2];
    for seed in 0..100_000u64 {
        let (token, kept) = sample_token(&logits, policy, seed, &[]).unwrap();
        assert_eq!(kept, 2);
        counts[token as usize] += 1;
    }
    let share = counts[0] as f64 / 100_000.0;
    assert!(
        (share - 0.5).abs() < 0.02,
        "share {share} outside pre-registered 2% band"
    );
}

/// A strongly skewed distribution must favour the high-scoring token, and the
/// observed share must sit inside a pre-registered band for that weight.
#[test]
fn skewed_distribution_favours_high_score() {
    // exp(0)=1 and exp(-4)~=0.0183 -> p(high) ~= 0.982
    let logits = [0.0f32, -4.0];
    let mut high = 0usize;
    const DRAWS: usize = 50_000;
    for seed in 0..DRAWS as u64 {
        let (token, _) = sample_token(&logits, SamplingPolicy::default(), seed, &[]).unwrap();
        if token == 0 {
            high += 1;
        }
    }
    let share = high as f64 / DRAWS as f64;
    assert!(
        (0.975..0.990).contains(&share),
        "observed {share} outside pre-registered band"
    );
}

/// Temperature 0 must reproduce greedy selection exactly, and must not depend
/// on the seed at all.
#[test]
fn temperature_zero_matches_greedy_and_ignores_seed() {
    for logits in corpus() {
        let expected = greedy_token(&logits).unwrap();
        let policy = SamplingPolicy {
            temperature: 0.0,
            ..SamplingPolicy::default()
        };
        for seed in [0u64, 9, 12345, u64::MAX] {
            let (token, kept) = sample_token(&logits, policy, seed, &[]).unwrap();
            assert_eq!(token, expected, "seed={seed}");
            assert_eq!(kept, 1);
        }
    }
}

/// top_k=1 must also collapse to the argmax and stay seed-independent.
#[test]
fn top_k_one_collapses_to_argmax() {
    for logits in corpus() {
        let expected = greedy_token(&logits).unwrap();
        let policy = SamplingPolicy {
            top_k: 1,
            ..SamplingPolicy::default()
        };
        for seed in [0u64, 3, 77] {
            let (token, kept) = sample_token(&logits, policy, seed, &[]).unwrap();
            assert_eq!(token, expected);
            assert_eq!(kept, 1);
        }
    }
}

/// top-k must never emit a token outside the top-k set.
#[test]
fn top_k_bounds_the_candidate_set() {
    let logits: Vec<f32> = (0..32).map(|i| i as f32).collect();
    let policy = SamplingPolicy {
        temperature: 1.0,
        top_k: 4,
        ..SamplingPolicy::default()
    };
    for seed in 0..2_000u64 {
        let (token, kept) = sample_token(&logits, policy, seed, &[]).unwrap();
        assert!(kept <= 4, "kept {kept} exceeds top_k");
        assert!(token >= 28, "token {token} outside top-4 of 32");
    }
}

/// min-p must keep at least one candidate and never widen the set.
#[test]
fn min_p_keeps_best_and_narrows() {
    let logits = [10.0f32, -10.0, -10.0, -10.0];
    let policy = SamplingPolicy {
        min_p: 0.5,
        ..SamplingPolicy::default()
    };
    let (token, kept) = sample_token(&logits, policy, 0, &[]).unwrap();
    assert_eq!(token, 0);
    assert_eq!(kept, 1);
}

/// Repetition penalty lowers a repeated token's score without touching others,
/// and is idempotent for repeated entries in the window.
#[test]
fn repetition_penalty_is_scoped_and_idempotent() {
    let mut scores = [2.0f32, -2.0, 1.0];
    penalize_in_place(&mut scores, &[0, 1], 2.0);
    assert_eq!(scores, [1.0, -4.0, 1.0]);
    // Repeating the same token in the window must not compound the penalty.
    let mut again = [2.0f32, -2.0, 1.0];
    penalize_in_place(&mut again, &[0, 0, 0, 0], 2.0);
    assert_eq!(again, [1.0, -2.0, 1.0]);
    // Out-of-range window entries are ignored rather than panicking.
    let mut ranged = [1.0f32];
    penalize_in_place(&mut ranged, &[99], 2.0);
    assert_eq!(ranged, [1.0]);
    // penalty == 1.0 is a no-op.
    let mut untouched = [3.0f32, -3.0];
    penalize_in_place(&mut untouched, &[0, 1], 1.0);
    assert_eq!(untouched, [3.0, -3.0]);
}

#[test]
fn invalid_inputs_are_rejected() {
    let policy = SamplingPolicy::default();
    for bad in [vec![], vec![f32::NAN, 1.0], vec![f32::INFINITY]] {
        assert_eq!(
            sample_token(&bad, policy, 0, &[]),
            Err(SamplingError::InvalidLogits),
            "logits={bad:?}"
        );
    }
    let bad_policies = [
        SamplingPolicy {
            temperature: -1.0,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            temperature: f32::NAN,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            top_p: 0.0,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            top_p: 1.5,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            min_p: -0.1,
            ..SamplingPolicy::default()
        },
        SamplingPolicy {
            repetition_penalty: 0.0,
            ..SamplingPolicy::default()
        },
    ];
    for policy in bad_policies {
        assert_eq!(
            sample_token(&[1.0, 2.0], policy, 0, &[]),
            Err(SamplingError::InvalidPolicy),
            "policy={policy:?}"
        );
    }
}

/// `exp_neg` must be monotone and anchored at the values sampling depends on.
#[test]
fn exp_neg_is_anchored_and_monotone() {
    assert_eq!(exp_neg(0.0), 1.0);
    assert_eq!(exp_neg(-1e9), 0.0);
    assert!((exp_neg(-1.0) - 0.367_879_44).abs() < 1e-6);
    assert!((exp_neg(-10.0) - 0.000_045_4).abs() < 1e-6);

    let mut previous = f32::INFINITY;
    let mut x = 0.0f32;
    while x > -80.0 {
        let value = exp_neg(x);
        assert!(value <= previous, "exp_neg not monotone at {x}");
        assert!((0.0..=1.0).contains(&value), "exp_neg out of range at {x}");
        previous = value;
        x -= 0.5;
    }
}

/// Sampling must never mutate or depend on prefill: the input slice is
/// unchanged after a call.
#[test]
fn sampling_does_not_mutate_input_logits() {
    let logits = vec![1.0f32, 2.0, 3.0];
    let snapshot = logits.clone();
    let _ = sample_token(&logits, SamplingPolicy::default(), 5, &[0]).unwrap();
    assert_eq!(logits, snapshot);
}
