//! Sparse attention: a small indexer scores blocks of past tokens, and the heads read only the best ones.

use fl_model::{Config, Indexer};
use fl_tensor::{Matrix, dot};
use rayon::prelude::*;

use crate::math::{rms_norm, sigmoid, softmax};

pub struct AttentionWeights<'a> {
    /// For each head, its query rows and then its output gate rows.
    pub query_gate: Matrix<'a>,
    pub key: Matrix<'a>,
    pub value: Matrix<'a>,
    pub out: Matrix<'a>,
    pub query_norm: Vec<f32>,
    pub key_norm: Vec<f32>,
    pub index_query: Matrix<'a>,
    pub index_key: Matrix<'a>,
    pub index_query_norm: Vec<f32>,
    pub index_key_norm: Vec<f32>,
}

#[derive(Clone)]
pub struct AttentionState {
    pub cells: Cells,
    /// The sum of the indexer keys in the block not complete yet.
    open: Vec<f32>,
}

/// What attention remembers of each token. It only grows, so forgetting the last tokens is cutting it.
#[derive(Clone, Default)]
pub struct Cells {
    keys: Vec<f32>,
    values: Vec<f32>,
    /// One key for each complete block.
    blocks: Vec<f32>,
}

impl AttentionState {
    pub fn new(c: &Indexer) -> Self {
        Self { cells: Cells::default(), open: vec![0.0; c.key_dim] }
    }

    /// Everything but the cells.
    pub fn without_cells(&self) -> Self {
        Self { cells: Cells::default(), open: self.open.clone() }
    }

    pub fn bytes(&self) -> usize {
        size_of::<f32>() * (self.cells.keys.len() + self.cells.values.len() + self.cells.blocks.len() + self.open.len())
    }
}

impl Cells {
    /// Those of the first `tokens`.
    pub fn first(&self, c: &Config, tokens: usize) -> Self {
        let [keys, values, blocks] = Self::lengths(c, tokens);
        Self {
            keys: self.keys[..keys].to_vec(),
            values: self.values[..values].to_vec(),
            blocks: self.blocks[..blocks].to_vec(),
        }
    }

    pub fn truncate(&mut self, c: &Config, tokens: usize) {
        let [keys, values, blocks] = Self::lengths(c, tokens);
        self.keys.truncate(keys);
        self.values.truncate(values);
        self.blocks.truncate(blocks);
    }

    fn lengths(c: &Config, tokens: usize) -> [usize; 3] {
        let cell = c.attention.kv_heads * c.attention.head_dim;
        [tokens * cell, tokens * cell, tokens / c.indexer.block * c.indexer.key_dim]
    }
}

/// `first` is the position of the first token in `x`.
pub fn forward(w: &AttentionWeights, c: &Config, state: &mut AttentionState, first: usize, x: &[f32]) -> Vec<f32> {
    let (a, index, eps) = (&c.attention, &c.indexer, c.norm_eps as f32);
    let (dim, index_dim) = (a.head_dim, index.key_dim);
    let rope = Rope::new(a.rope_dims, a.rope_base);

    let mut keys = w.key.mul(x);
    for (t, token) in keys.chunks_exact_mut(a.kv_heads * dim).enumerate() {
        for k in token.chunks_exact_mut(dim) {
            rms_norm(k, &w.key_norm, eps);
            rope.rotate(k, first + t);
        }
    }
    state.cells.keys.extend(keys);
    state.cells.values.extend(w.value.mul(x));

    for (t, key) in w.index_key.mul(x).chunks_exact(index_dim).enumerate() {
        state.open.iter_mut().zip(key).for_each(|(sum, k)| *sum += k);
        let position = first + t;
        if (position + 1).is_multiple_of(index.block) {
            let mut key = std::mem::replace(&mut state.open, vec![0.0; index_dim]);
            key.iter_mut().for_each(|k| *k /= index.block as f32);
            rms_norm(&mut key, &w.index_key_norm, eps);
            // A block stands where its first token does.
            rope.rotate(&mut key, position + 1 - index.block);
            state.cells.blocks.extend(key);
        }
    }

    let query_gate = w.query_gate.mul(x);
    let index_query = w.index_query.mul(x);
    let mut out = vec![0.0; x.len() / w.key.cols() * a.heads * dim];
    out.par_chunks_exact_mut(a.heads * dim).enumerate().for_each(|(t, out)| {
        let position = first + t;
        let mut queries = index_query[t * index.heads * index_dim..][..index.heads * index_dim].to_vec();
        for q in queries.chunks_exact_mut(index_dim) {
            rms_norm(q, &w.index_query_norm, eps);
            rope.rotate(q, position);
        }
        let cells = select(index, &queries, &state.cells.blocks, position);

        let query_gate = &query_gate[t * a.heads * 2 * dim..];
        for (h, (y, query_gate)) in out.chunks_exact_mut(dim).zip(query_gate.chunks_exact(2 * dim)).enumerate() {
            let (query, gate) = query_gate.split_at(dim);
            let mut q = query.to_vec();
            rms_norm(&mut q, &w.query_norm, eps);
            rope.rotate(&mut q, position);
            let kv_head = h * a.kv_heads / a.heads;
            let at = |cell: usize| (cell * a.kv_heads + kv_head) * dim;
            let scale = 1.0 / (dim as f32).sqrt();
            let mut weights: Vec<f32> =
                cells.iter().map(|&i| dot(&q, &state.cells.keys[at(i)..][..dim]) * scale).collect();
            softmax(&mut weights);
            for (&cell, p) in cells.iter().zip(weights) {
                y.iter_mut().zip(&state.cells.values[at(cell)..][..dim]).for_each(|(y, v)| *y += p * v);
            }
            y.iter_mut().zip(gate).for_each(|(y, g)| *y *= sigmoid(*g));
        }
    });
    w.out.mul(&out)
}

/// The tokens that the one at `position` reads, in order: those of the best complete blocks, and all since.
fn select(c: &Indexer, queries: &[f32], blocks: &[f32], position: usize) -> Vec<usize> {
    let complete = (position + 1) / c.block;
    let budget = c.top_k / c.block;
    let mut chosen: Vec<usize> = (0..complete).collect();
    if complete > budget {
        let score = |block: &[f32]| queries.chunks_exact(c.key_dim).map(|q| dot(q, block).max(0.0)).sum::<f32>();
        let scores: Vec<f32> = blocks.chunks_exact(c.key_dim).take(complete).map(score).collect();
        // Equal scores go to the older block, so that the choice is always the same.
        chosen.select_nth_unstable_by(budget, |&a, &b| scores[b].total_cmp(&scores[a]).then(a.cmp(&b)));
        chosen.truncate(budget);
        chosen.sort_unstable();
    }
    let open = complete * c.block..position + 1;
    chosen.into_iter().flat_map(|b| b * c.block..(b + 1) * c.block).chain(open).collect()
}

/// Rotary positions on the first dimensions of a head. Text has one position for all three axes of the model's
/// multimodal variant, which then is the plain one.
struct Rope {
    frequencies: Vec<f32>,
}

impl Rope {
    fn new(dims: usize, base: f64) -> Self {
        let frequency = |i: usize| base.powf(-2.0 * i as f64 / dims as f64) as f32;
        Self { frequencies: (0..dims / 2).map(frequency).collect() }
    }

    fn rotate(&self, x: &mut [f32], position: usize) {
        let half = self.frequencies.len();
        let (a, b) = x[..2 * half].split_at_mut(half);
        for ((a, b), f) in a.iter_mut().zip(b).zip(&self.frequencies) {
            let (sin, cos) = (position as f32 * f).sin_cos();
            (*a, *b) = (*a * cos - *b * sin, *b * cos + *a * sin);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_the_best_blocks_and_the_open_one() {
        let c = Indexer { heads: 1, key_dim: 1, top_k: 4, block: 2 };
        let blocks = [1.0, 5.0, 3.0, 9.0];
        assert_eq!(select(&c, &[1.0], &blocks, 2), [0, 1, 2]);
        assert_eq!(select(&c, &[1.0], &blocks, 6), [2, 3, 4, 5, 6]);
        assert_eq!(select(&c, &[1.0], &blocks, 7), [2, 3, 6, 7]);
        assert_eq!(select(&c, &[-1.0], &blocks, 7), [0, 1, 2, 3]);
    }
}
