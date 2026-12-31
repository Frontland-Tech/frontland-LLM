use std::ops::Range;

use fl_gguf::DType;
use rayon::prelude::*;

use crate::simd::mul_rows;
use crate::{can_decode, decode};

/// A matrix in its stored form, usually straight from the mapped model file.
#[derive(Clone, Copy)]
pub struct Matrix<'a> {
    data: &'a [u8],
    dtype: DType,
    rows: usize,
    cols: usize,
}

/// Rows handed to a thread at a time.
const BLOCK: usize = 32;

impl<'a> Matrix<'a> {
    /// `None` if the type cannot be decoded or the sizes disagree.
    pub fn new(data: &'a [u8], dtype: DType, rows: usize, cols: usize) -> Option<Self> {
        let len = dtype.block_len() as usize;
        let ok = can_decode(dtype)
            && cols > 0
            && cols.is_multiple_of(len)
            && (cols / len * dtype.block_bytes() as usize).checked_mul(rows) == Some(data.len());
        ok.then_some(Self { data, dtype, rows, cols })
    }

    pub fn rows(&self) -> usize {
        self.rows
    }

    pub fn cols(&self) -> usize {
        self.cols
    }

    pub fn dtype(&self) -> DType {
        self.dtype
    }

    pub fn data(&self) -> &'a [u8] {
        self.data
    }

    fn row_bytes(&self) -> usize {
        self.cols / self.dtype.block_len() as usize * self.dtype.block_bytes() as usize
    }

    /// Some of the rows, as a matrix of their own.
    pub fn slice(&self, rows: Range<usize>) -> Self {
        let n = self.row_bytes();
        Self { data: &self.data[rows.start * n..rows.end * n], rows: rows.len(), ..*self }
    }

    pub fn row(&self, r: usize, out: &mut [f32]) {
        decode(self.dtype, self.slice(r..r + 1).data, out);
    }

    /// Has the system read what is not in memory yet, without waiting for it. Without this a mapped file is read
    /// one piece after another, as each is touched, which is far slower than the disk.
    pub fn prefetch(&self) {
        #[cfg(target_os = "linux")]
        {
            /// The smallest page there is; for larger ones the call fails, and nothing is lost.
            const PAGE: usize = 4096;
            let start = self.data.as_ptr() as usize / PAGE * PAGE;
            let len = self.data.as_ptr() as usize + self.data.len() - start;
            // SAFETY: MADV_WILLNEED only starts reads. It changes no memory, whatever the range holds.
            unsafe { libc::madvise(start as *mut libc::c_void, len, libc::MADV_WILLNEED) };
        }
    }

    /// All of it, row after row.
    pub fn to_vec(&self) -> Vec<f32> {
        let mut out = vec![0.0; self.rows * self.cols];
        decode(self.dtype, self.data, &mut out);
        out
    }

    /// The product with each input vector of `cols` values in `inputs`: `rows` values for each, one after another.
    pub fn mul(&self, inputs: &[f32]) -> Vec<f32> {
        let n = inputs.len() / self.cols;
        assert_eq!(n * self.cols, inputs.len(), "inputs are not whole vectors");
        let mut by_row = vec![0.0; self.rows * n];
        if n == 0 {
            return by_row;
        }
        by_row.par_chunks_mut(BLOCK * n).enumerate().for_each_init(
            || vec![0.0; self.cols],
            |row, (i, out)| {
                let first = i * BLOCK;
                let part = self.slice(first..first + out.len() / n);
                mul_rows(self.dtype, part.data, inputs, row, out);
            },
        );
        if n == 1 {
            return by_row;
        }
        let mut out = vec![0.0; by_row.len()];
        out.par_chunks_mut(self.rows).enumerate().for_each(|(i, out)| {
            for (y, row) in out.iter_mut().zip(by_row.chunks_exact(n)) {
                *y = row[i];
            }
        });
        out
    }
}
