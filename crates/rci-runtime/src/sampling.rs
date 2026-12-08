//! Seeded sampling policies over a validated logits row.
//!
//! Greedy selection in [`crate::generation`] is unchanged and remains the
//! default. Everything here is additive and only runs when a caller asks for a
//! sampling policy.
//!
//! # Reproducibility contract
//!
//! For a fixed `(logits, policy, seed)` this module returns the same token on
//! every supported target. That promise is only honest because the arithmetic
//! below is built exclusively from IEEE-754 exact operations (`+ - * /`, and
//! `sqrt` via `f32::sqrt`, which is correctly rounded and specified):
//!
//! - [`Rng`] is PCG-XSH-RR 64/32 using wrapping integer arithmetic.
//! - [`exp_neg`] is a range-reduced polynomial evaluation, not a libm call.
//!   `f32::exp` is a platform libm binding and differs in the last bits between
//!   x86-64 and AArch64, which would silently break bit-reproducibility.
//!
//! No `fma` is used, so contract-free fused multiply-add contraction cannot
//! differ between targets. Ties are broken by lowest token ID everywhere.

/// A validating policy for stochastic selection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SamplingPolicy {
    /// `0.0` makes selection deterministic: the highest score wins.
    pub temperature: f32,
    /// `1` keeps only the best token. Must be `>= 1`.
    pub top_k: usize,
    /// `1.0` keeps the full distribution. Must be in `(0.0, 1.0]`.
    pub top_p: f32,
    /// Tokens below `max_score * min_p` are dropped. Must be in `[0.0, 1.0]`.
    pub min_p: f32,
    /// Penalty divisor applied to tokens already in the window. Must be finite
    /// and `> 0`; `1.0` disables it.
    pub repetition_penalty: f32,
}

impl Default for SamplingPolicy {
    fn default() -> Self {
        Self {
            temperature: 1.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            repetition_penalty: 1.0,
        }
    }
}

/// A rejected policy or logits row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum SamplingError {
    /// Logits are empty, contain a non-finite value, or do not fit `u32` indices.
    InvalidLogits,
    /// A policy field is out of its documented range.
    InvalidPolicy,
    /// The RNG was asked for a bounded value with an empty range.
    RngRange,
}

impl std::fmt::Display for SamplingError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::InvalidLogits => write!(
                f,
                "sampling requires nonempty finite logits with u32 token indices"
            ),
            Self::InvalidPolicy => write!(f, "sampling policy is outside its documented range"),
            Self::RngRange => write!(f, "rng bound must be nonzero"),
        }
    }
}

impl std::error::Error for SamplingError {}

/// PCG-XSH-RR 64/32 (`pcg32`), a small explicit-state generator.
///
/// Chosen over the `rand` crate so the stream is pinned by this crate's own
/// version rather than by a transitive dependency's release history.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Rng {
    state: u64,
    inc: u64,
}

impl Rng {
    const MULTIPLIER: u64 = 6_364_136_223_846_793_005;

    /// Build a generator from an explicit seed and stream selector.
    ///
    /// Distinct `stream` values produce independent sequences for the same
    /// seed, which is what per-sequence batching (W5) will need.
    pub fn new(seed: u64, stream: u64) -> Self {
        let mut rng = Self {
            state: 0,
            inc: (stream << 1) | 1,
        };
        rng.state = rng
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(rng.inc);
        rng.state = rng.state.wrapping_add(seed);
        rng.state = rng
            .state
            .wrapping_mul(Self::MULTIPLIER)
            .wrapping_add(rng.inc);
        rng
    }

    /// Next 32-bit output.
    pub fn next_u32(&mut self) -> u32 {
        let old = self.state;
        self.state = old.wrapping_mul(Self::MULTIPLIER).wrapping_add(self.inc);
        let xorshifted = (((old >> 18) ^ old) >> 27) as u32;
        let rot = (old >> 59) as u32;
        xorshifted.rotate_right(rot)
    }

    /// Uniform in `[0, 1)` with 24 bits of resolution.
    ///
    /// The value is `[0, 1)` by construction, `2^-24`-spaced, and every result
    /// is exactly representable, so comparisons against cumulative weights are
    /// identical on both targets.
    pub fn next_unit_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    /// Uniform in `[0, bound)`. `bound` must be nonzero.
    ///
    /// Uses rejection sampling rather than modulo so the distribution is exact.
    pub fn next_below(&mut self, bound: usize) -> Result<usize, SamplingError> {
        if bound == 0 {
            return Err(SamplingError::RngRange);
        }
        let bound = bound as u64;
        let zone = u64::from(u32::MAX) + 1;
        let limit = zone - (zone % bound);
        loop {
            let value = u64::from(self.next_u32());
            if value < limit {
                return Ok((value % bound) as usize);
            }
        }
    }
}

/// `exp(x)` for `x <= 0`, without libm.
///
/// Range reduction by `ln2` (split in two parts to keep the product exact
/// enough), then a degree-6 Taylor polynomial in `[-ln2/2, ln2/2]`, then
/// `2^n` by exponent field construction. Accurate to a few ULP on
/// `[-88, 0]`, which is all that sampling weights need; what matters far more
/// is that it is *identical* on every target.
pub fn exp_neg(x: f32) -> f32 {
    if x >= 0.0 {
        return 1.0;
    }
    if x < -87.0 {
        return 0.0;
    }
    const LN2_HI: f32 = 0.693_145_75;
    const LN2_LO: f32 = 1.428_606_8e-6;
    const INV_LN2: f32 = 1.442_695_1;

    let k = (x * INV_LN2).round();
    let r = (x - k * LN2_HI) - k * LN2_LO;
    // Taylor: sum_{i<=6} r^i / i!, evaluated by Horner.
    let poly = 1.0
        + r * (1.0
            + r * (0.5
                + r * (1.0 / 6.0 + r * (1.0 / 24.0 + r * (1.0 / 120.0 + r * (1.0 / 720.0))))));
    poly * pow2(k as i32)
}

/// Exact `2^k` as an `f32` bit pattern for `-126 <= k <= 0`.
///
/// Built from the exponent field rather than `powi`, because `powi` may lower
/// to a libm `powif` call whose last bits are platform-dependent. `x <= 0`
/// bounds `k` to that range, and the `x < -87.0` early return keeps the
/// subnormal region out of this function entirely.
fn pow2(k: i32) -> f32 {
    debug_assert!((-126..=0).contains(&k));
    f32::from_bits(((k + 127) as u32) << 23)
}

/// Apply the repetition penalty in place over `window`.
///
/// A penalized token's score is divided by `penalty` when positive, multiplied
/// when negative, so penalizing always reduces the score. `window` is the
/// tokens already committed, in any order; repeats are idempotent.
pub fn penalize_in_place(scores: &mut [f32], window: &[u32], penalty: f32) {
    if penalty == 1.0 {
        return;
    }
    // Deduplicate first: a token that appears many times in the window must be
    // penalized once, not once per occurrence, or the penalty compounds.
    let mut seen: Vec<u32> = window.to_vec();
    seen.sort_unstable();
    seen.dedup();
    for &token in &seen {
        if let Some(score) = scores.get_mut(token as usize) {
            if *score > 0.0 {
                *score /= penalty;
            } else {
                *score *= penalty;
            }
        }
    }
}

/// Select a token using `policy`, `seed` and the already-committed `window`.
///
/// `logits` must be one contiguous row: `len()` is the vocabulary. Ties break
/// by lowest token ID. Returns the token and the number of candidates that
/// survived filtering, which callers use for observable selection reports.
pub fn sample_token(
    logits: &[f32],
    policy: SamplingPolicy,
    seed: u64,
    window: &[u32],
) -> Result<(u32, usize), SamplingError> {
    validate_policy(policy)?;
    validate_logits(logits)?;

    let mut scores = logits.to_vec();
    penalize_in_place(&mut scores, window, policy.repetition_penalty);

    // Temperature 0 is deterministic; keep it independent of the RNG entirely so
    // a caller cannot accidentally make greedy output depend on the seed.
    if policy.temperature == 0.0 {
        return Ok((argmax(&scores), 1));
    }

    let temperature = f64::from(policy.temperature);
    for score in &mut scores {
        *score = (f64::from(*score) / temperature) as f32;
    }

    let mut candidates: Vec<usize> = (0..scores.len()).collect();

    // top-k: stable partial selection by score, ties by lowest id.
    if policy.top_k != 0 && policy.top_k < candidates.len() {
        candidates.sort_by(|a, b| {
            scores[*b]
                .partial_cmp(&scores[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.cmp(b))
        });
        candidates.truncate(policy.top_k);
    }

    // min-p relative to the surviving maximum score.
    if policy.min_p > 0.0 {
        let best = candidates
            .iter()
            .map(|i| scores[*i])
            .fold(f32::NEG_INFINITY, f32::max);
        if best > f32::NEG_INFINITY {
            let floor = best * policy.min_p;
            // Keep every token at or above the floor, plus the single best token
            // so the distribution can never become empty. NaN scores were
            // rejected already, so these comparisons are total.
            let best_index = argmax_of(&scores, &candidates);
            candidates.retain(|i| scores[*i] >= floor || *i == best_index);
        }
    }

    if candidates.is_empty() {
        return Ok((argmax(&scores), 1));
    }

    let weights = softmax_over(&scores, &candidates);

    // top-p: keep the shortest prefix in descending score order whose mass
    // reaches `top_p`. The boundary token is always included.
    let kept = if policy.top_p < 1.0 {
        let mut order: Vec<usize> = (0..candidates.len()).collect();
        order.sort_by(|a, b| {
            weights[*b]
                .partial_cmp(&weights[*a])
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(candidates[*a].cmp(&candidates[*b]))
        });
        let mut cumulative = 0.0f32;
        let mut count = 0usize;
        for &index in &order {
            cumulative += weights[index];
            count += 1;
            if cumulative >= policy.top_p {
                break;
            }
        }
        let keep: std::collections::BTreeSet<usize> =
            order.into_iter().take(count.max(1)).collect();
        let mut filtered = Vec::with_capacity(count);
        let mut renormalized = Vec::with_capacity(count);
        for (index, token) in candidates.iter().enumerate() {
            if keep.contains(&index) {
                filtered.push(*token);
                renormalized.push(weights[index]);
            }
        }
        (filtered, renormalized)
    } else {
        (candidates, weights)
    };

    let (filtered, renormalized) = kept;
    let candidates_len = filtered.len();
    // `validate_logits` bounded the vocabulary by `u32`, so this cannot truncate.
    let to_token = |index: usize| -> u32 { filtered[index] as u32 };

    let total: f32 = renormalized.iter().sum();
    // `total` is a sum of non-negative finite weights, so it is never NaN; a
    // non-positive total means every weight underflowed to zero.
    if total <= 0.0 {
        return Ok((to_token(0), candidates_len));
    }

    let mut rng = Rng::new(seed, 0);
    let target = rng.next_unit_f32() * total;
    let mut cumulative = 0.0f32;
    for (index, weight) in renormalized.iter().enumerate() {
        cumulative += *weight;
        if target < cumulative {
            return Ok((to_token(index), candidates_len));
        }
    }
    Ok((to_token(candidates_len - 1), candidates_len))
}

fn argmax_of(scores: &[f32], candidates: &[usize]) -> usize {
    let mut best = candidates[0];
    for &index in candidates.iter().skip(1) {
        if scores[index] > scores[best] {
            best = index;
        }
    }
    best
}

fn argmax(scores: &[f32]) -> u32 {
    let mut best = 0usize;
    for i in 1..scores.len() {
        if scores[i] > scores[best] {
            best = i;
        }
    }
    best as u32
}

fn softmax_over(scores: &[f32], candidates: &[usize]) -> Vec<f32> {
    let best = candidates
        .iter()
        .map(|i| scores[*i])
        .fold(f32::NEG_INFINITY, f32::max);
    let mut weights = Vec::with_capacity(candidates.len());
    let mut total = 0.0f32;
    for &index in candidates {
        let weight = exp_neg(scores[index] - best);
        total += weight;
        weights.push(weight);
    }
    if total > 0.0 {
        for weight in &mut weights {
            *weight /= total;
        }
    }
    weights
}

fn validate_logits(logits: &[f32]) -> Result<(), SamplingError> {
    if logits.is_empty()
        || u32::try_from(logits.len() - 1).is_err()
        || logits.iter().any(|x| !x.is_finite())
    {
        return Err(SamplingError::InvalidLogits);
    }
    Ok(())
}

fn validate_policy(policy: SamplingPolicy) -> Result<(), SamplingError> {
    let temperature_ok = policy.temperature.is_finite() && policy.temperature >= 0.0;
    let top_p_ok = policy.top_p > 0.0 && policy.top_p <= 1.0;
    let min_p_ok = (0.0..=1.0).contains(&policy.min_p);
    let penalty_ok = policy.repetition_penalty.is_finite() && policy.repetition_penalty > 0.0;
    if !(temperature_ok && top_p_ok && min_p_ok && penalty_ok && policy.top_k != usize::MAX) {
        return Err(SamplingError::InvalidPolicy);
    }
    Ok(())
}
