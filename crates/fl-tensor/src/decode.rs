//! Stored weights to `f32`. The block layouts are ggml's.

use fl_gguf::DType;

pub fn can_decode(dtype: DType) -> bool {
    use DType::*;
    matches!(dtype, F32 | F16 | BF16 | Q8_0 | Q4_K | Q5_K | Q6_K | IQ4_NL | IQ4_XS)
}

/// Decodes whole blocks from `src` into `out`. Panics if the sizes disagree or `can_decode` is false.
#[inline(always)]
pub fn decode(dtype: DType, src: &[u8], out: &mut [f32]) {
    use DType::*;
    let (len, bytes) = (dtype.block_len() as usize, dtype.block_bytes() as usize);
    assert!(out.len().is_multiple_of(len) && src.len() == out.len() / len * bytes, "{dtype}: sizes disagree");
    match dtype {
        F32 => each(src, out, |b: &[u8; 4], y: &mut [f32; 1]| y[0] = f32::from_le_bytes(*b)),
        F16 => each(src, out, |b: &[u8; 2], y: &mut [f32; 1]| y[0] = half(*b)),
        BF16 => each(src, out, |b: &[u8; 2], y: &mut [f32; 1]| {
            y[0] = f32::from_bits(u32::from(u16::from_le_bytes(*b)) << 16);
        }),
        Q8_0 => each(src, out, q8_0),
        Q4_K => each(src, out, q4_k),
        Q5_K => each(src, out, q5_k),
        Q6_K => each(src, out, q6_k),
        IQ4_NL => each(src, out, iq4_nl),
        IQ4_XS => each(src, out, iq4_xs),
        _ => panic!("{dtype} cannot be decoded"),
    }
}

#[inline(always)]
fn each<const B: usize, const N: usize>(src: &[u8], out: &mut [f32], f: impl Fn(&[u8; B], &mut [f32; N])) {
    for (b, y) in src.as_chunks::<B>().0.iter().zip(out.as_chunks_mut::<N>().0) {
        f(b, y);
    }
}

/// IEEE half precision to `f32`, exactly.
#[inline(always)]
fn half(b: [u8; 2]) -> f32 {
    let h = u32::from(u16::from_le_bytes(b));
    let sign = (h & 0x8000) << 16;
    let magnitude = match (h >> 10 & 0x1f, h & 0x3ff) {
        // Subnormal: a multiple of 2^-24.
        (0, m) => (m as f32 * f32::from_bits(0x3380_0000)).to_bits(),
        (31, m) => 0x7f80_0000 | m << 13,
        (e, m) => (e + 112) << 23 | m << 13,
    };
    f32::from_bits(sign | magnitude)
}

#[inline(always)]
fn half_at(b: &[u8], at: usize) -> f32 {
    half([b[at], b[at + 1]])
}

#[inline(always)]
fn q8_0(b: &[u8; 34], y: &mut [f32; 32]) {
    let d = half_at(b, 0);
    for (y, &q) in y.iter_mut().zip(&b[2..]) {
        *y = f32::from(q as i8) * d;
    }
}

/// The eight 6-bit scales and eight 6-bit offsets that Q4_K and Q5_K pack into 12 bytes.
#[inline(always)]
fn scales_and_mins(s: &[u8]) -> ([u8; 8], [u8; 8]) {
    let (mut scale, mut min) = ([0; 8], [0; 8]);
    for j in 0..4 {
        scale[j] = s[j] & 63;
        min[j] = s[j + 4] & 63;
        scale[j + 4] = s[j + 8] & 15 | s[j] >> 6 << 4;
        min[j + 4] = s[j + 8] >> 4 | s[j + 4] >> 6 << 4;
    }
    (scale, min)
}

/// Q4_K, and Q5_K when `high` holds the fifth bits.
#[inline(always)]
fn q45_k(b: &[u8], high: Option<&[u8; 32]>, low: &[u8; 128], y: &mut [f32; 256]) {
    let (d, dmin) = (half_at(b, 0), half_at(b, 2));
    let (scale, min) = scales_and_mins(&b[4..16]);
    for (i, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (d, m) = (d * f32::from(scale[i]), dmin * f32::from(min[i]));
        let q: &[u8; 32] = low[i / 2 * 32..][..32].try_into().unwrap();
        let shift = i % 2 * 4;
        for l in 0..32 {
            let mut v = q[l] >> shift & 15;
            if let Some(h) = high {
                v |= (h[l] >> i & 1) << 4;
            }
            y[l] = d * f32::from(v) - m;
        }
    }
}

#[inline(always)]
fn q4_k(b: &[u8; 144], y: &mut [f32; 256]) {
    q45_k(b, None, b[16..].try_into().unwrap(), y);
}

#[inline(always)]
fn q5_k(b: &[u8; 176], y: &mut [f32; 256]) {
    q45_k(b, Some(b[16..48].try_into().unwrap()), b[48..].try_into().unwrap(), y);
}

#[inline(always)]
fn q6_k(b: &[u8; 210], y: &mut [f32; 256]) {
    let (low, high, scale, d) = (&b[..128], &b[128..192], &b[192..208], half_at(b, 208));
    for (i, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (half_block, part) = (i / 4, i % 4);
        let l: &[u8; 32] = low[half_block * 64 + part % 2 * 32..][..32].try_into().unwrap();
        let h: &[u8; 32] = high[half_block * 32..][..32].try_into().unwrap();
        for (k, y) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
            let d = d * f32::from(scale[i * 2 + k] as i8);
            let (l, h) = (&l.as_chunks::<16>().0[k], &h.as_chunks::<16>().0[k]);
            for (y, (l, h)) in y.iter_mut().zip(l.iter().zip(h)) {
                let q = l >> (part / 2 * 4) & 15 | (h >> (part * 2) & 3) << 4;
                *y = d * f32::from(q as i8 - 32);
            }
        }
    }
}

const IQ4: [f32; 16] = [-127., -104., -83., -65., -49., -35., -22., -10., 1., 13., 25., 38., 53., 69., 89., 113.];

#[inline(always)]
fn iq4(d: f32, q: &[u8; 16], y: &mut [f32; 32]) {
    let values = IQ4.map(|v| d * v);
    for (j, &q) in q.iter().enumerate() {
        y[j] = values[usize::from(q & 15)];
        y[j + 16] = values[usize::from(q >> 4)];
    }
}

#[inline(always)]
fn iq4_nl(b: &[u8; 18], y: &mut [f32; 32]) {
    iq4(half_at(b, 0), b[2..].try_into().unwrap(), y);
}

#[inline(always)]
fn iq4_xs(b: &[u8; 136], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    let high = u16::from_le_bytes([b[2], b[3]]);
    for (i, (y, q)) in y.as_chunks_mut::<32>().0.iter_mut().zip(b[8..].as_chunks::<16>().0).enumerate() {
        let scale = b[4 + i / 2] >> (i % 2 * 4) & 15 | ((high >> (2 * i) & 3) as u8) << 4;
        iq4(d * (f32::from(scale) - 32.0), q, y);
    }
}
