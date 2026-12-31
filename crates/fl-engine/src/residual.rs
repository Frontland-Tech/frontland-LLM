//! Hyper-connections: the residual is several streams, and each block reads a gated mix of them.

use fl_tensor::Matrix;
use rayon::prelude::*;

use crate::math::{rms_norm, sigmoid, silu};

pub struct Mix<'a> {
    pub norm: Vec<f32>,
    pub down: Matrix<'a>,
    pub up: Matrix<'a>,
    /// Absent after the last layer, where nothing is added back.
    pub inject: Option<Matrix<'a>>,
    pub embedding: usize,
    pub eps: f32,
}

impl Mix<'_> {
    /// Returns the block's input for each token, and how much of its output each stream takes.
    pub fn mix(&self, hidden: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let (width, embedding) = (self.norm.len(), self.embedding);
        let streams = (width / embedding) as f32;
        let mut normed = hidden.to_vec();
        normed.par_chunks_exact_mut(width).for_each(|token| {
            for (x, w) in token.chunks_exact_mut(embedding).zip(self.norm.chunks_exact(embedding)) {
                rms_norm(x, w, self.eps);
            }
        });
        let mut low = self.down.mul(&normed);
        low.iter_mut().for_each(|v| *v = silu(*v / streams));
        let gates = self.up.mul(&low);
        let mut mixed = vec![0.0; hidden.len() / width * embedding];
        mixed
            .par_chunks_exact_mut(embedding)
            .zip(normed.par_chunks_exact(width).zip(gates.par_chunks_exact(width)))
            .for_each(|(out, (normed, gates))| {
                for (x, g) in normed.chunks_exact(embedding).zip(gates.chunks_exact(embedding)) {
                    for ((y, x), g) in out.iter_mut().zip(x).zip(g) {
                        *y += sigmoid(*g) * x;
                    }
                }
                out.iter_mut().for_each(|y| *y /= streams);
            });
        let mut inject = self.inject.map(|m| m.mul(&normed)).unwrap_or_default();
        inject.iter_mut().for_each(|v| *v = 2.0 * sigmoid(*v / streams));
        (mixed, inject)
    }
}

/// Adds a block's output to every stream.
pub fn add(hidden: &mut [f32], output: &[f32], inject: &[f32], embedding: usize) {
    let streams = hidden.len() / output.len();
    hidden
        .par_chunks_exact_mut(streams * embedding)
        .zip(output.par_chunks_exact(embedding).zip(inject.par_chunks_exact(streams)))
        .for_each(|(token, (output, inject))| {
            for (stream, w) in token.chunks_exact_mut(embedding).zip(inject) {
                stream.iter_mut().zip(output).for_each(|(h, y)| *h += w * y);
            }
        });
}
