use fl_gguf::{DType, Gguf};
use fl_tensor::{Matrix, decode, delta_step, dot};

fn golden() -> Gguf {
    // Made by tools/quant_golden.py.
    Gguf::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/golden.gguf")).unwrap()
}

fn decoded(dtype: DType, data: &[u8]) -> Vec<f32> {
    let mut out = vec![0.0; data.len() / dtype.block_bytes() as usize * dtype.block_len() as usize];
    decode(dtype, data, &mut out);
    out
}

#[test]
fn decodes_like_ggml() {
    let g = golden();
    let mut types = 0;
    for t in g.tensors().iter().filter(|t| !t.name.ends_with(".values")) {
        let got = decoded(t.dtype, g.data(&t.name).unwrap());
        let expected = decoded(DType::F32, g.data(&format!("{}.values", t.name)).unwrap());
        assert_eq!(got.len(), expected.len());
        for (i, (a, b)) in got.iter().zip(&expected).enumerate() {
            assert!((a - b).abs() <= b.abs() * 1e-6, "{} value {i}: {a}, not {b}", t.name);
        }
        types += 1;
    }
    assert_eq!(types, 21);
}

/// A slow and obvious product must agree with the parallel one, and an input's result may not depend on the others.
#[test]
fn products() {
    let g = golden();
    for name in ["Q4_K", "IQ4_NL", "F16"] {
        let t = g.tensor(name).unwrap();
        let m = Matrix::new(g.data(name).unwrap(), t.dtype, 3, 256).unwrap();
        let inputs: Vec<f32> = (0..5 * 256).map(|i| (i as f32 * 0.37).sin()).collect();
        let all = m.mul(&inputs);
        let values = m.to_vec();
        for (i, x) in inputs.chunks(256).enumerate() {
            let alone = m.mul(x);
            assert_eq!(alone, all[i * 3..][..3]);
            for (r, row) in values.chunks(256).enumerate() {
                let sum: f64 = row.iter().zip(x).map(|(a, b)| f64::from(*a) * f64::from(*b)).sum();
                let size: f64 = row.iter().zip(x).map(|(a, b)| f64::from(a * b).abs()).sum();
                assert!((f64::from(alone[r]) - sum).abs() <= size * 1e-6, "{name}: {} is not {sum}", alone[r]);
            }
        }
        assert_eq!(m.slice(1..3).mul(&inputs[..256]), all[1..3]);
    }
    assert!(Matrix::new(&[0; 18], DType::IQ4_NL, 1, 31).is_none());
    assert!(Matrix::new(&[0; 18], DType::IQ4_NL, 2, 32).is_none());
}

#[test]
fn short_dot() {
    let a: Vec<f32> = (0..37).map(|i| i as f32).collect();
    assert_eq!(dot(&a, &a), a.iter().map(|x| x * x).sum());
    assert_eq!(dot(&[], &[]), 0.0);
}

#[test]
fn delta_rule_by_hand() {
    // 2 x 1 state: decayed to (1, 2), recalls 1*1 + 2*1 = 3 for the key (1, 1), and moves half way to 5.
    let (mut state, mut out) = ([2.0, 4.0], [0.0]);
    delta_step(&mut state, &[1.0, 0.0], &[1.0, 1.0], &[5.0], 0.5, 0.5, &mut out);
    assert_eq!((state, out), ([2.0, 3.0], [2.0]));
}
