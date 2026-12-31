//! N-gram embeddings (PLE): each token and those before it are hashed into rows of a very large table, whose
//! content joins the residual streams at one layer.

use fl_model::{Config, Ngram};
use fl_tensor::Matrix;
use rayon::prelude::*;

use crate::math::{rms_norm, sigmoid, silu};

pub struct NgramWeights<'a> {
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    pub key_norm: Vec<f32>,
    pub query_norm: Vec<f32>,
    pub conv_norm: Vec<f32>,
    /// For each channel, its dilated convolution, oldest token first.
    pub conv: Vec<f32>,
}

#[derive(Clone)]
pub struct NgramState {
    /// The last tokens, which the next n-grams include.
    tokens: Vec<u32>,
    /// The convolution's input for the last tokens.
    recent: Vec<f32>,
}

impl NgramState {
    pub fn new(c: &Config) -> Self {
        let width = c.embedding * c.hyper.streams;
        Self {
            // Before the first token there is only the end of another text.
            tokens: vec![c.ngram.eos_token; c.ngram.size - 1],
            recent: vec![0.0; (c.ngram.conv_kernel - 1) * c.ngram.size * width],
        }
    }

    pub fn bytes(&self) -> usize {
        size_of::<f32>() * (self.tokens.len() + self.recent.len())
    }
}

/// Returns what to add to `hidden`.
pub fn forward(
    w: &NgramWeights,
    table: &Matrix,
    config: &Config,
    state: &mut NgramState,
    tokens: &[u32],
    hidden: &[f32],
) -> Vec<f32> {
    let (c, embedding, eps) = (&config.ngram, config.embedding, config.norm_eps as f32);
    let width = embedding * config.hyper.streams;

    state.tokens.extend(tokens);
    let mut embeddings = Vec::with_capacity(tokens.len() * w.key.cols());
    let mut row = vec![0.0; c.head_dim];
    for r in state.tokens.windows(c.size).flat_map(|window| rows(c, window)) {
        table.slice(r..r + 1).prefetch();
    }
    for window in state.tokens.windows(c.size) {
        for r in rows(c, window) {
            table.row(r, &mut row);
            embeddings.extend_from_slice(&row);
        }
    }
    state.tokens.drain(..tokens.len());

    let mut keys = w.key.mul(&embeddings);
    let values = w.value.mul(&embeddings);
    let mut out = vec![0.0; hidden.len()];
    let mut normed = vec![0.0; hidden.len()];
    out.par_chunks_exact_mut(width)
        .zip(normed.par_chunks_exact_mut(width))
        .zip(keys.par_chunks_exact_mut(width))
        .zip(hidden.par_chunks_exact(width).zip(values.par_chunks_exact(embedding)))
        .for_each(|(((out, normed), keys), (hidden, value))| {
            for s in (0..width).step_by(embedding) {
                let stream = s..s + embedding;
                let key = &mut keys[stream.clone()];
                rms_norm(key, &w.key_norm[stream.clone()], eps);
                let mut query = hidden[stream.clone()].to_vec();
                rms_norm(&mut query, &w.query_norm[stream.clone()], eps);
                let gate = fl_tensor::dot(key, &query) / (embedding as f32).sqrt();
                let gate = sigmoid(gate.abs().max(1e-6).sqrt() * sign(gate));
                out[stream.clone()].iter_mut().zip(value).for_each(|(y, v)| *y = gate * v);
                let normed = &mut normed[stream.clone()];
                normed.copy_from_slice(&out[stream.clone()]);
                rms_norm(normed, &w.conv_norm[stream], eps);
            }
        });

    let mut history = std::mem::take(&mut state.recent);
    history.extend(normed);
    out.par_chunks_exact_mut(width).enumerate().for_each(|(t, out)| {
        let mut sum = vec![0.0; width];
        for i in 0..c.conv_kernel {
            let past = &history[(t + i * c.size) * width..][..width];
            for (ch, (y, x)) in sum.iter_mut().zip(past).enumerate() {
                *y += w.conv[ch * c.conv_kernel + i] * x;
            }
        }
        out.iter_mut().zip(sum).for_each(|(o, y)| *o += silu(y));
    });
    history.drain(..tokens.len() * width);
    state.recent = history;
    out
}

fn sign(x: f32) -> f32 {
    if x == 0.0 { 0.0 } else { x.signum() }
}

/// The table rows for the last token of `window`: `heads` for its bigram, then for its trigram, and so on.
fn rows(c: &Ngram, window: &[u32]) -> impl Iterator<Item = usize> {
    let mut before = window.iter().rev().copied();
    let mut mixed = u64::from(before.next().unwrap_or(c.eos_token)).wrapping_mul(c.multipliers[0]);
    let mut ended = false;
    let mut rows = Vec::with_capacity(c.head_offsets.len());
    for (n, token) in before.enumerate() {
        // Nothing before an end of text counts.
        ended |= token == c.eos_token;
        let token = if ended { c.eos_token } else { token };
        mixed ^= u64::from(token).wrapping_mul(c.multipliers[n + 1]);
        let heads = n * c.heads..(n + 1) * c.heads;
        rows.extend(heads.map(|h| (mixed % c.head_vocab_sizes[h] + c.head_offsets[h]) as usize));
    }
    rows.into_iter()
}
