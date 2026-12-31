//! Gated DeltaNet: linear attention whose memory is one matrix per head.

use fl_model::DeltaNet;
use fl_tensor::{Matrix, delta_step};
use rayon::prelude::*;

use crate::math::{rms_norm, sigmoid, silu, softplus, unit};

pub struct DeltaNetWeights<'a> {
    /// Query, key and value rows together.
    pub qkv: Matrix<'a>,
    pub gate: Matrix<'a>,
    pub beta: Matrix<'a>,
    pub alpha: Matrix<'a>,
    pub out: Matrix<'a>,
    /// For each query, key and value channel, its short convolution, oldest token first.
    pub conv: Vec<f32>,
    /// The negated decay rate of each value head.
    pub rate: Vec<f32>,
    pub alpha_bias: Vec<f32>,
    pub norm: Vec<f32>,
}

#[derive(Clone)]
pub struct DeltaNetState {
    /// `qkv` of the last tokens, which the convolution still needs.
    recent: Vec<f32>,
    /// One matrix per value head, `key x value`.
    heads: Vec<f32>,
}

impl DeltaNetState {
    pub fn new(c: &DeltaNet) -> Self {
        let channels = c.state * (2 * c.key_heads + c.value_heads);
        Self { recent: vec![0.0; (c.conv_kernel - 1) * channels], heads: vec![0.0; c.value_heads * c.state * c.state] }
    }

    pub fn bytes(&self) -> usize {
        size_of::<f32>() * (self.recent.len() + self.heads.len())
    }
}

pub fn forward(w: &DeltaNetWeights, c: &DeltaNet, eps: f64, state: &mut DeltaNetState, x: &[f32]) -> Vec<f32> {
    let (dim, eps) = (c.state, eps as f32);
    let (channels, value_at) = (w.qkv.rows(), 2 * dim * c.key_heads);

    let mut history = std::mem::take(&mut state.recent);
    history.extend(w.qkv.mul(x));
    let tokens = history.len() / channels - (c.conv_kernel - 1);
    let mut qkv = vec![0.0; tokens * channels];
    qkv.par_chunks_exact_mut(channels).enumerate().for_each(|(t, out)| {
        for (i, past) in history[t * channels..].chunks_exact(channels).take(c.conv_kernel).enumerate() {
            for (ch, (y, x)) in out.iter_mut().zip(past).enumerate() {
                *y += w.conv[ch * c.conv_kernel + i] * x;
            }
        }
        out.iter_mut().for_each(|y| *y = silu(*y));
        out[..value_at].chunks_exact_mut(dim).for_each(|head| unit(head, eps));
    });
    history.drain(..tokens * channels);
    state.recent = history;

    let gate = w.gate.mul(x);
    let beta = w.beta.mul(x);
    let alpha = w.alpha.mul(x);
    let scale = 1.0 / (dim as f32).sqrt();

    // The heads do not depend on each other, so each runs through all tokens by itself.
    let by_head: Vec<Vec<f32>> = state
        .heads
        .par_chunks_exact_mut(dim * dim)
        .enumerate()
        .map(|(h, memory)| {
            let mut out = vec![0.0; tokens * dim];
            for (t, y) in out.chunks_exact_mut(dim).enumerate() {
                let at = t * c.value_heads + h;
                let decay = (w.rate[h] * softplus(alpha[at] + w.alpha_bias[h])).exp();
                let head = |from: usize, h: usize| &qkv[t * channels + from + h * dim..][..dim];
                // Files store value heads so that this one goes with key head `h mod key_heads`.
                let key_head = h % c.key_heads;
                let (q, k, v) = (head(0, key_head), head(dim * c.key_heads, key_head), head(value_at, h));
                delta_step(memory, q, k, v, decay, sigmoid(beta[at]), y);
                y.iter_mut().for_each(|y| *y *= scale);
                rms_norm(y, &w.norm, eps);
                let gate = &gate[(t * c.value_heads + h) * dim..][..dim];
                y.iter_mut().zip(gate).for_each(|(y, g)| *y *= sigmoid(*g));
            }
            out
        })
        .collect();

    let mut joined = Vec::with_capacity(tokens * dim * c.value_heads);
    for t in 0..tokens {
        by_head.iter().for_each(|head| joined.extend_from_slice(&head[t * dim..][..dim]));
    }
    w.out.mul(&joined)
}
