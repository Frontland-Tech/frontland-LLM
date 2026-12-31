//! Picks the next token.

use std::collections::HashMap;
use std::hash::{BuildHasher, RandomState};

/// How to pick tokens. The defaults always take the most likely one.
#[derive(Clone, Debug, PartialEq)]
pub struct Sampling {
    /// 0 takes the most likely token.
    pub temperature: f32,
    /// Only the `top_k` most likely tokens; 0 means all.
    pub top_k: usize,
    /// Only the most likely tokens that together reach this probability.
    pub top_p: f32,
    /// Only tokens at least this likely, relative to the most likely one.
    pub min_p: f32,
    pub presence_penalty: f32,
    pub frequency_penalty: f32,
    /// Added to the logits of these tokens.
    pub bias: Vec<(u32, f32)>,
    /// The same seed gives the same reply.
    pub seed: Option<u64>,
}

impl Default for Sampling {
    fn default() -> Self {
        Self {
            temperature: 0.0,
            top_k: 0,
            top_p: 1.0,
            min_p: 0.0,
            presence_penalty: 0.0,
            frequency_penalty: 0.0,
            bias: Vec::new(),
            seed: None,
        }
    }
}

pub struct Sampler {
    how: Sampling,
    random: u64,
    /// How often each token was written.
    counts: HashMap<u32, u32>,
}

impl Sampler {
    pub fn new(how: Sampling) -> Self {
        let random = how.seed.unwrap_or_else(|| RandomState::new().hash_one(0));
        Self { how, random, counts: HashMap::new() }
    }

    /// Picks a token. `logits` is changed.
    pub fn pick(&mut self, logits: &mut [f32]) -> u32 {
        let c = &self.how;
        for (token, bias) in &c.bias {
            if let Some(l) = logits.get_mut(*token as usize) {
                *l += bias;
            }
        }
        if c.presence_penalty != 0.0 || c.frequency_penalty != 0.0 {
            for (token, n) in &self.counts {
                logits[*token as usize] -= c.presence_penalty + c.frequency_penalty * *n as f32;
            }
        }
        // Of equal logits, the first.
        let best = (0..logits.len()).fold(0, |best, i| if logits[i] > logits[best] { i } else { best });
        let token = if c.temperature > 0.0 { self.draw(logits, best) } else { best } as u32;
        *self.counts.entry(token).or_default() += 1;
        token
    }

    fn draw(&mut self, logits: &[f32], best: usize) -> usize {
        let c = &self.how;
        // How likely each token is, relative to the best. Those that even all together would never be drawn
        // are left out, which spares sorting the whole vocabulary.
        let weight = |i: usize| f64::from((logits[i] - logits[best]) / c.temperature).exp();
        let floor = f64::from(c.min_p).max(1e-13);
        let mut some: Vec<(usize, f64)> = (0..logits.len()).map(|i| (i, weight(i))).filter(|t| t.1 >= floor).collect();
        let order = |a: &(usize, f64), b: &(usize, f64)| b.1.total_cmp(&a.1).then(a.0.cmp(&b.0));
        if c.top_k > 0 && c.top_k < some.len() {
            some.select_nth_unstable_by(c.top_k - 1, order);
            some.truncate(c.top_k);
        }
        some.sort_unstable_by(order);
        if c.top_p < 1.0 {
            let enough = f64::from(c.top_p) * some.iter().map(|t| t.1).sum::<f64>();
            let mut sum = 0.0;
            let reached = some.iter().position(|t| {
                sum += t.1;
                sum >= enough
            });
            some.truncate(reached.map_or(some.len(), |i| i + 1));
        }
        let mut at = self.random() * some.iter().map(|t| t.1).sum::<f64>();
        for (token, weight) in &some {
            at -= weight;
            if at < 0.0 {
                return *token;
            }
        }
        // Rounding can leave `at` at the very end. Logits that are not numbers leave no token at all.
        some.last().map_or(best, |t| t.0)
    }

    /// From 0 up to, but not including, 1 (SplitMix64).
    fn random(&mut self) -> f64 {
        self.random = self.random.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.random;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        (z ^ (z >> 31)) as f64 / 2f64.powi(64) * (1.0 - f64::EPSILON)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// How often each of four tokens is drawn, in thousandths.
    fn shares(how: Sampling) -> [u32; 4] {
        let mut sampler = Sampler::new(Sampling { seed: Some(7), ..how });
        let mut n = [0; 4];
        for _ in 0..100_000 {
            // Probabilities 0.1, 0.4, 0.3 and 0.2.
            n[sampler.pick(&mut [0.1f32.ln(), 0.4f32.ln(), 0.3f32.ln(), 0.2f32.ln()]) as usize] += 1;
        }
        n.map(|n| (n + 50) / 100)
    }

    fn close(a: [u32; 4], b: [u32; 4]) -> bool {
        a.iter().zip(b).all(|(a, b)| a.abs_diff(b) <= 6 && (b > 0 || *a == 0))
    }

    #[test]
    fn draws_as_often_as_asked() {
        let one = || Sampling { temperature: 1.0, ..Sampling::default() };
        assert!(close(shares(one()), [100, 400, 300, 200]));
        assert!(close(shares(Sampling { top_k: 2, ..one() }), [0, 571, 429, 0]));
        assert!(close(shares(Sampling { top_p: 0.65, ..one() }), [0, 571, 429, 0]));
        assert!(close(shares(Sampling { min_p: 0.45, ..one() }), [0, 444, 333, 222]));
        assert!(close(shares(Sampling { bias: vec![(1, -100.0)], ..one() }), [167, 0, 500, 333]));
        // Squared and scaled back: 1, 16, 9 and 4 of 30.
        assert!(close(shares(Sampling { temperature: 0.5, ..one() }), [33, 533, 300, 133]));
        assert_eq!(shares(Sampling::default()), [0, 1000, 0, 0]);
    }

    #[test]
    fn penalties_count_what_was_written() {
        let mut s = Sampler::new(Sampling { frequency_penalty: 1.0, ..Sampling::default() });
        let picked: Vec<u32> = (0..5).map(|_| s.pick(&mut [2.5, 1.0])).collect();
        assert_eq!(picked, [0, 0, 1, 0, 1]);
    }

    #[test]
    fn survives_logits_that_are_not_numbers() {
        let mut s = Sampler::new(Sampling { temperature: 1.0, top_p: 0.5, ..Sampling::default() });
        assert_eq!(s.pick(&mut [f32::NAN; 3]), 0);
    }
}
