//! Checks a published model. It needs the weights (32 GB) and about a minute:
//! `FL_QWEN4=…/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf cargo test --release -p fl-engine --test real -- --ignored`

use fl_engine::{Engine, Logits};
use fl_gguf::Model;

#[test]
#[ignore = "needs the weights, named by FL_QWEN4"]
fn qwen4_ud_iq4_xs() {
    let model = Model::open(std::env::var("FL_QWEN4").expect("FL_QWEN4 names the model file")).unwrap();
    let engine = Engine::new(&model).unwrap();
    let expected: Vec<(u32, usize, f32)> = include_str!("data/qwen4-ud-iq4_xs.txt")
        .lines()
        .filter(|l| !l.starts_with('#'))
        .map(|l| {
            let mut v = l.split(' ');
            let mut next = || v.next().unwrap();
            (next().parse().unwrap(), next().parse().unwrap(), next().parse().unwrap())
        })
        .collect();
    let tokens: Vec<u32> = expected.iter().map(|e| e.0).collect();
    let logits = engine.forward(&mut engine.start(), &tokens, Logits::All).unwrap();
    for (i, (row, &(_, best, logit))) in logits.chunks(engine.vocab_len()).zip(&expected).enumerate() {
        let max = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        assert!(row[best] == max && (max - logit).abs() < 1e-3, "token {i}: {best} has {}, not {logit}", row[best]);
    }
}
