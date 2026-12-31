//! Stored weights to `f32`. The block layouts are ggml's.

use fl_gguf::DType;

use crate::grids;

pub fn can_decode(dtype: DType) -> bool {
    use DType::*;
    matches!(
        dtype,
        F32 | F16
            | BF16
            | Q8_0
            | Q2_0
            | Q4_0
            | Q5_0
            | Q5_1
            | Q2_K
            | Q3_K
            | Q4_K
            | Q5_K
            | Q6_K
            | IQ1_S
            | IQ1_M
            | IQ2_XXS
            | IQ2_XS
            | IQ2_S
            | IQ3_XXS
            | IQ3_S
            | IQ4_NL
            | IQ4_XS
    )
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
        Q2_0 => each(src, out, q2_0),
        Q4_0 => each(src, out, q4_0),
        Q5_0 => each(src, out, q5_0),
        Q5_1 => each(src, out, q5_1),
        Q2_K => each(src, out, q2_k),
        Q3_K => each(src, out, q3_k),
        Q4_K => each(src, out, q4_k),
        Q5_K => each(src, out, q5_k),
        Q6_K => each(src, out, q6_k),
        IQ1_S => each(src, out, iq1_s),
        IQ1_M => each(src, out, iq1_m),
        IQ2_XXS => each(src, out, iq2_xxs),
        IQ2_XS => each(src, out, iq2_xs),
        IQ2_S => each(src, out, iq2_s),
        IQ3_XXS => each(src, out, iq3_xxs),
        IQ3_S => each(src, out, iq3_s),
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

#[inline(always)]
fn q2_0(b: &[u8; 18], y: &mut [f32; 64]) {
    let d = half_at(b, 0);
    for (y, &q) in y.as_chunks_mut::<4>().0.iter_mut().zip(&b[2..]) {
        for (j, y) in y.iter_mut().enumerate() {
            *y = f32::from((q >> (2 * j) & 3) as i8 - 1) * d;
        }
    }
}

#[inline(always)]
fn q4_0(b: &[u8; 18], y: &mut [f32; 32]) {
    let d = half_at(b, 0);
    for j in 0..16 {
        y[j] = f32::from((b[2 + j] & 15) as i8 - 8) * d;
        y[j + 16] = f32::from((b[2 + j] >> 4) as i8 - 8) * d;
    }
}

/// The 5-bit numbers of Q5_0 and Q5_1: the fifth bits, then the others.
#[inline(always)]
fn five_bits(b: &[u8; 20]) -> [i8; 32] {
    let high = u32::from_le_bytes([b[0], b[1], b[2], b[3]]);
    let mut q = [0; 32];
    for j in 0..16 {
        q[j] = (b[4 + j] & 15 | ((high >> j & 1) as u8) << 4) as i8;
        q[j + 16] = (b[4 + j] >> 4 | ((high >> (j + 16) & 1) as u8) << 4) as i8;
    }
    q
}

#[inline(always)]
fn q5_0(b: &[u8; 22], y: &mut [f32; 32]) {
    let d = half_at(b, 0);
    for (y, q) in y.iter_mut().zip(five_bits(b[2..].try_into().unwrap())) {
        *y = f32::from(q - 16) * d;
    }
}

#[inline(always)]
fn q5_1(b: &[u8; 24], y: &mut [f32; 32]) {
    let (d, min) = (half_at(b, 0), half_at(b, 2));
    for (y, q) in y.iter_mut().zip(five_bits(b[4..].try_into().unwrap())) {
        *y = f32::from(q) * d + min;
    }
}

#[inline(always)]
fn q2_k(b: &[u8; 84], y: &mut [f32; 256]) {
    let (d, dmin) = (half_at(b, 80), half_at(b, 82));
    for (i, y) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let (d, m) = (d * f32::from(b[i] & 15), dmin * f32::from(b[i] >> 4));
        let q: &[u8; 16] = b[16 + i / 8 * 32 + i % 2 * 16..][..16].try_into().unwrap();
        for (y, q) in y.iter_mut().zip(q) {
            *y = d * f32::from(q >> (i % 8 / 2 * 2) & 3) - m;
        }
    }
}

#[inline(always)]
fn q3_k(b: &[u8; 110], y: &mut [f32; 256]) {
    let (high, low, s, d) = (&b[..32], &b[32..96], &b[96..108], half_at(b, 108));
    for (i, y) in y.as_chunks_mut::<16>().0.iter_mut().enumerate() {
        let scale = s[i % 8] >> (i / 8 * 4) & 15 | (s[8 + i % 4] >> (i / 4 * 2) & 3) << 4;
        let d = d * f32::from(scale as i8 - 32);
        let q: &[u8; 16] = low[i / 8 * 32 + i % 2 * 16..][..16].try_into().unwrap();
        let h: &[u8; 16] = high[i % 2 * 16..][..16].try_into().unwrap();
        for (y, (q, h)) in y.iter_mut().zip(q.iter().zip(h)) {
            let q = q >> (i % 8 / 2 * 2) & 3 | (h >> (i / 2) & 1) << 2;
            *y = d * f32::from(q as i8 - 4);
        }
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

/// `values` times `d`, negated where `signs` has a bit.
#[inline(always)]
fn signed<const N: usize>(d: f32, values: &[i8; N], signs: u32, y: &mut [f32]) {
    let y: &mut [f32; N] = y.try_into().unwrap();
    for j in 0..N {
        y[j] = f32::from_bits((d * f32::from(values[j])).to_bits() ^ (signs >> j & 1) << 31);
    }
}

/// Eight signs from the seven that are stored: the number of negative ones is even.
#[inline(always)]
fn even_signs(seven: u32) -> u32 {
    seven & 127 | ((seven & 127).count_ones() & 1) << 7
}

#[inline(always)]
fn u16_at(b: &[u8], at: usize) -> u16 {
    u16::from_le_bytes([b[at], b[at + 1]])
}

#[inline(always)]
fn u32_at(b: &[u8], at: usize) -> u32 {
    u32::from_le_bytes([b[at], b[at + 1], b[at + 2], b[at + 3]])
}

#[inline(always)]
fn iq2_xxs(b: &[u8; 66], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    for (i, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (index, s) = (&b[2 + 8 * i..][..4], u32_at(b, 6 + 8 * i));
        let d = d * (0.5 + (s >> 28) as f32) * 0.25;
        for (l, y) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            signed(d, &grids::IQ2XXS[usize::from(index[l])], even_signs(s >> (7 * l)), y);
        }
    }
}

/// The scale of one half of a group of 32, for IQ2_XS and IQ2_S.
#[inline(always)]
fn iq2_scale(d: f32, scales: u8, half: usize) -> f32 {
    d * (0.5 + f32::from(scales >> (4 * half) & 15)) * 0.25
}

#[inline(always)]
fn iq2_xs(b: &[u8; 74], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    for (i, y) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let q = u16_at(b, 2 + 2 * i);
        let d = iq2_scale(d, b[66 + i / 4], i % 4 / 2);
        signed(d, &grids::IQ2XS[usize::from(q & 511)], even_signs(u32::from(q >> 9)), y);
    }
}

#[inline(always)]
fn iq2_s(b: &[u8; 82], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    for (i, y) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let index = usize::from(b[2 + i]) | usize::from(b[66 + i / 4] >> (i % 4 * 2) & 3) << 8;
        let d = iq2_scale(d, b[74 + i / 4], i % 4 / 2);
        signed(d, &grids::IQ2S[index], u32::from(b[34 + i]), y);
    }
}

#[inline(always)]
fn iq3_xxs(b: &[u8; 98], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    for (i, y) in y.as_chunks_mut::<32>().0.iter_mut().enumerate() {
        let (index, s) = (&b[2 + 8 * i..][..8], u32_at(b, 66 + 4 * i));
        let d = d * (0.5 + (s >> 28) as f32) * 0.5;
        for (l, y) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
            let signs = even_signs(s >> (7 * l));
            signed(d, &grids::IQ3XXS[usize::from(index[2 * l])], signs, &mut y[..4]);
            signed(d, &grids::IQ3XXS[usize::from(index[2 * l + 1])], signs >> 4, &mut y[4..]);
        }
    }
}

#[inline(always)]
fn iq3_s(b: &[u8; 110], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    for (i, y) in y.as_chunks_mut::<4>().0.iter_mut().enumerate() {
        let index = usize::from(b[2 + i]) | usize::from(b[66 + i / 8] >> (i % 8) & 1) << 8;
        let d = d * f32::from(1 + 2 * (b[106 + i / 16] >> (i % 16 / 8 * 4) & 15));
        signed(d, &grids::IQ3S[index], u32::from(b[74 + i / 2] >> (i % 2 * 4)), y);
    }
}

/// Eight values of IQ1_S and IQ1_M: -1, 0 or 1, all moved by an eighth.
#[inline(always)]
fn iq1(d: f32, index: usize, down: bool, y: &mut [f32; 8]) {
    let delta = if down { -0.125 } else { 0.125 };
    for (y, &v) in y.iter_mut().zip(&grids::IQ1S[index]) {
        *y = d * (f32::from(v) + delta);
    }
}

#[inline(always)]
fn iq1_s(b: &[u8; 50], y: &mut [f32; 256]) {
    let d = half_at(b, 0);
    for (i, y) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let h = u16_at(b, 34 + i / 4 * 2);
        let index = usize::from(b[2 + i]) | usize::from(h >> (i % 4 * 3) & 7) << 8;
        iq1(d * f32::from(2 * (h >> 12 & 7) + 1), index, h >> 15 == 1, y);
    }
}

#[inline(always)]
fn iq1_m(b: &[u8; 56], y: &mut [f32; 256]) {
    // Four numbers of 16 bits: four scales of 3 bits each, and a piece of the block's scale on top.
    let s: [u16; 4] = std::array::from_fn(|i| u16_at(b, 48 + 2 * i));
    let d = half((s[0] >> 12 | s[1] >> 12 << 4 | s[2] >> 12 << 8 | s[3] >> 12 << 12).to_le_bytes());
    for (i, y) in y.as_chunks_mut::<8>().0.iter_mut().enumerate() {
        let h = b[32 + i / 2] >> (i % 2 * 4);
        let scale = s[i / 8] >> (i % 8 / 2 * 3) & 7;
        iq1(d * f32::from(2 * scale + 1), usize::from(b[i]) | usize::from(h & 7) << 8, h & 8 != 0, y);
    }
}
