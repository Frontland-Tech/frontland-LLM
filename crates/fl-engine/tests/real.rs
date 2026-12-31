//! Checks the published models. It needs the weights, and about a minute for each model:
//! `FL_QWEN4=…-00001-of-00002.gguf FL_FLASH_NEXT=… cargo test --release -p fl-engine --test real -- --ignored`

use fl_engine::{Engine, Logits};
use fl_gguf::Model;

#[test]
#[ignore = "needs the weights (32 GB), named by FL_QWEN4"]
fn qwen4_ud_iq4_xs() {
    check("FL_QWEN4", include_str!("data/qwen4-ud-iq4_xs.txt"));
}

#[test]
#[ignore = "needs the weights (68 GB), named by FL_FLASH_NEXT"]
fn flash_next_gsq_rco_iq2_xs() {
    check("FL_FLASH_NEXT", include_str!("data/flash-next-gsq-rco-iq2_xs.txt"));
}

fn check(variable: &str, expected: &str) {
    let model = Model::open(std::env::var(variable).expect("the variable names the model file")).unwrap();
    let engine = Engine::new(&model).unwrap();
    let expected: Vec<(u32, usize, f32)> = expected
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
