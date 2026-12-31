//! Mixture of experts: each token goes through the few experts its router picks, and one shared by all.

use fl_model::Experts;
use fl_tensor::Matrix;
use rayon::prelude::*;

use crate::math::{sigmoid, silu, softmax};

/// A gated feed-forward block. For the routed experts, the rows of all of them, one expert after another.
pub struct FeedForward<'a> {
    pub gate: Matrix<'a>,
    pub up: Matrix<'a>,
    pub down: Matrix<'a>,
}

pub struct ExpertWeights<'a> {
    pub router: Matrix<'a>,
    pub experts: FeedForward<'a>,
    pub shared: FeedForward<'a>,
    pub shared_gate: Matrix<'a>,
}

impl FeedForward<'_> {
    /// Expert `i` of `n`.
    fn expert(&self, i: usize, n: usize) -> Self {
        let part = |m: Matrix<'_>| m.rows() / n * i..m.rows() / n * (i + 1);
        Self {
            gate: self.gate.slice(part(self.gate)),
            up: self.up.slice(part(self.up)),
            down: self.down.slice(part(self.down)),
        }
    }

    fn forward(&self, x: &[f32]) -> Vec<f32> {
        let mut hidden = self.gate.mul(x);
        hidden.iter_mut().zip(self.up.mul(x)).for_each(|(g, u)| *g = silu(*g) * u);
        self.down.mul(&hidden)
    }
}

pub fn forward(w: &ExpertWeights, c: &Experts, x: &[f32]) -> Vec<f32> {
    let embedding = w.router.cols();
    // The tokens that use each expert, with their weights.
    let mut users: Vec<Vec<(usize, f32)>> = vec![Vec::new(); c.count];
    for (t, probabilities) in w.router.mul(x).chunks_exact_mut(c.count).enumerate() {
        softmax(probabilities);
        let mut order: Vec<usize> = (0..c.count).collect();
        order.sort_unstable_by(|&a, &b| probabilities[b].total_cmp(&probabilities[a]).then(a.cmp(&b)));
        order.truncate(c.used);
        let sum: f32 = order.iter().map(|&e| probabilities[e]).sum();
        order.iter().for_each(|&e| users[e].push((t, probabilities[e] / sum)));
    }
    let used = |e: &usize| !users[*e].is_empty();
    for e in (0..c.count).filter(used) {
        let FeedForward { gate, up, down } = w.experts.expert(e, c.count);
        [gate, up, down].iter().for_each(Matrix::prefetch);
    }
    let outputs: Vec<Vec<f32>> = users
        .par_iter()
        .enumerate()
        .map(|(e, users)| {
            if users.is_empty() {
                return Vec::new();
            }
            let x: Vec<f32> = users.iter().flat_map(|&(t, _)| &x[t * embedding..][..embedding]).copied().collect();
            w.experts.expert(e, c.count).forward(&x)
        })
        .collect();

    let mut out = w.shared.forward(x);
    for (y, gate) in out.chunks_exact_mut(embedding).zip(w.shared_gate.mul(x)) {
        let gate = sigmoid(gate);
        y.iter_mut().for_each(|y| *y *= gate);
    }
    // Always from the first expert to the last: the sum must not depend on what else is in the batch.
    for (users, output) in users.iter().zip(&outputs) {
        for (&(t, weight), y) in users.iter().zip(output.chunks_exact(embedding)) {
            out[t * embedding..][..embedding].iter_mut().zip(y).for_each(|(o, y)| *o += weight * y);
        }
    }
    out
}
