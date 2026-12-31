//! Loops compiled twice: for the build's baseline (SSE4.2) and for AVX2, chosen at run time. Neither uses fused
//! multiply-add, and sums always run over the same 16 lanes, so both give the same bits.

use fl_gguf::DType;

use crate::decode::decode;

/// Declares `$name` as `$body`, compiled for both instruction sets.
macro_rules! both {
    ($(#[$doc:meta])* pub fn $name:ident($($arg:ident: $ty:ty),*) $(-> $ret:ty)? = $body:ident;) => {
        $(#[$doc])*
        pub fn $name($($arg: $ty),*) $(-> $ret)? {
            #[cfg(target_arch = "x86_64")]
            {
                #[target_feature(enable = "avx2")]
                fn avx2($($arg: $ty),*) $(-> $ret)? {
                    $body($($arg),*)
                }
                if is_x86_feature_detected!("avx2") {
                    // SAFETY: the processor has AVX2.
                    return unsafe { avx2($($arg),*) };
                }
            }
            $body($($arg),*)
        }
    };
}

both! {
    /// The sum of products of two slices of one length.
    pub fn dot(a: &[f32], b: &[f32]) -> f32 = dot_body;
}

both! {
    /// Multiplies stored rows by inputs: `out[r * n + i]` is row `r` times input `i` of the `n` in `inputs`.
    /// `row` is scratch space for one decoded row.
    pub fn mul_rows(dtype: DType, rows: &[u8], inputs: &[f32], row: &mut [f32], out: &mut [f32]) = mul_rows_body;
}

both! {
    /// One step of the gated delta rule on the state of one head, a `key.len()` x `value.len()` matrix `S`:
    /// `S *= decay; S += key ⊗ (value - keyᵀS) * beta; out = queryᵀS`.
    pub fn delta_step(
        state: &mut [f32], query: &[f32], key: &[f32], value: &[f32], decay: f32, beta: f32, out: &mut [f32]
    ) = delta_step_body;
}

const LANES: usize = 16;

#[inline(always)]
fn dot_body(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    let (a, a_rest) = a.as_chunks::<LANES>();
    let (b, b_rest) = b.as_chunks::<LANES>();
    let mut sums = [0f32; LANES];
    for (a, b) in a.iter().zip(b) {
        for l in 0..LANES {
            sums[l] += a[l] * b[l];
        }
    }
    for (s, (a, b)) in sums.iter_mut().zip(a_rest.iter().zip(b_rest)) {
        *s += a * b;
    }
    let mut n = LANES;
    while n > 1 {
        n /= 2;
        for l in 0..n {
            sums[l] += sums[l + n];
        }
    }
    sums[0]
}

#[inline(always)]
fn mul_rows_body(dtype: DType, rows: &[u8], inputs: &[f32], row: &mut [f32], out: &mut [f32]) {
    let cols = row.len();
    let row_bytes = cols / dtype.block_len() as usize * dtype.block_bytes() as usize;
    for (stored, out) in rows.chunks_exact(row_bytes).zip(out.chunks_exact_mut(inputs.len() / cols)) {
        decode(dtype, stored, row);
        for (x, y) in inputs.chunks_exact(cols).zip(out) {
            *y = dot_body(row, x);
        }
    }
}

#[inline(always)]
fn delta_step_body(
    state: &mut [f32],
    query: &[f32],
    key: &[f32],
    value: &[f32],
    decay: f32,
    beta: f32,
    out: &mut [f32],
) {
    let n = value.len();
    assert!(out.len() == n && state.len() == key.len() * n && query.len() == key.len());
    out.fill(0.0);
    for (row, &k) in state.chunks_exact_mut(n).zip(key) {
        for (s, recalled) in row.iter_mut().zip(&mut *out) {
            *s *= decay;
            *recalled += *s * k;
        }
    }
    let mut change = [0f32; 256];
    let change = &mut change[..n];
    for ((c, v), recalled) in change.iter_mut().zip(value).zip(&*out) {
        *c = (v - recalled) * beta;
    }
    out.fill(0.0);
    for ((row, &k), &q) in state.chunks_exact_mut(n).zip(key).zip(query) {
        for ((s, c), y) in row.iter_mut().zip(&*change).zip(&mut *out) {
            *s += k * c;
            *y += *s * q;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// On a processor with AVX2 this compares both versions; elsewhere they are the same one.
    #[test]
    fn both_versions_give_the_same_bits() {
        let values: Vec<f32> = (0..2048).map(|i| (i as f32 * 0.7).sin() * 1.3).collect();
        let (a, b) = values.split_at(1024);
        assert_eq!(dot(&a[..777], &b[..777]).to_bits(), dot_body(&a[..777], &b[..777]).to_bits());

        // Any bytes are valid here, except that a scale must be finite.
        for (dtype, size) in [(DType::Q4_K, 144), (DType::Q5_K, 176), (DType::Q6_K, 210), (DType::IQ4_XS, 136)] {
            let stored: Vec<u8> = (0..size * 2).map(|i| (i * 89 % 251) as u8 & 0x3f).collect();
            let (mut row, mut x, mut y) = ([0.0; 256], [0.0; 8], [0.0; 8]);
            mul_rows(dtype, &stored, a, &mut row, &mut x);
            mul_rows_body(dtype, &stored, a, &mut row, &mut y);
            assert_eq!(x.map(f32::to_bits), y.map(f32::to_bits), "{dtype}");
        }

        let (mut s, mut t, mut x, mut y) = (a.to_vec(), a.to_vec(), [0.0; 32], [0.0; 32]);
        delta_step(&mut s, &b[..32], &b[32..64], &b[64..96], 0.9, 0.4, &mut x);
        delta_step_body(&mut t, &b[..32], &b[32..64], &b[64..96], 0.9, 0.4, &mut y);
        assert!(s == t && x == y);
    }
}
