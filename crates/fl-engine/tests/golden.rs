use fl_engine::{Engine, Logits};
use fl_gguf::{DType, Model};

struct Golden {
    model: Model,
    tokens: Vec<u32>,
    logits: Vec<f32>,
}

fn golden() -> Golden {
    // Made by tools/qwen4_golden.py from the official implementation.
    let model = Model::open(concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tiny.gguf")).unwrap();
    let data = |name, dtype| {
        let t = model.tensor(name).unwrap();
        assert_eq!(t.info.dtype, dtype);
        t.data.as_chunks::<4>().0
    };
    let tokens = data("test.tokens", DType::I32).iter().map(|b| u32::from_le_bytes(*b)).collect();
    let logits = data("test.logits", DType::F32).iter().map(|b| f32::from_le_bytes(*b)).collect();
    Golden { model, tokens, logits }
}

#[test]
fn same_logits_as_the_official_implementation() {
    let g = golden();
    let engine = Engine::new(&g.model).unwrap();
    let logits = engine.forward(&mut engine.start(), &g.tokens, Logits::All).unwrap();
    assert_eq!(logits.len(), g.logits.len());
    let differences: Vec<f32> = logits.iter().zip(&g.logits).map(|(a, b)| (a - b).abs()).collect();
    // The logits spread by 0.93. The official code's own rounding, against itself in f64, is 1.4e-4 at most and
    // 4e-6 on average.
    let worst = differences.iter().copied().fold(0.0, f32::max);
    let mean = differences.iter().sum::<f32>() / differences.len() as f32;
    assert!(worst < 5e-4 && mean < 1e-5, "differences: {worst} at most, {mean} on average");
}

#[test]
fn reading_in_parts_changes_nothing() {
    let g = golden();
    let engine = Engine::new(&g.model).unwrap();
    let whole = engine.forward(&mut engine.start(), &g.tokens, Logits::All).unwrap();
    for part in [1, 2, 3, 5, 17, 64] {
        let mut state = engine.start();
        let parts: Vec<f32> =
            g.tokens.chunks(part).flat_map(|t| engine.forward(&mut state, t, Logits::All).unwrap()).collect();
        assert!(parts == whole, "parts of {part}");
        assert_eq!(state.len(), g.tokens.len());
    }
}

#[test]
fn a_clone_continues_by_itself() {
    let g = golden();
    let engine = Engine::new(&g.model).unwrap();
    let (first, rest) = g.tokens.split_at(33);
    let mut state = engine.start();
    engine.forward(&mut state, first, Logits::Last).unwrap();
    let mut other = state.clone();
    engine.forward(&mut other, &[1, 2, 3], Logits::Last).unwrap();
    let last = engine.forward(&mut state, rest, Logits::Last).unwrap();
    assert_eq!(last, engine.forward(&mut engine.start(), &g.tokens, Logits::Last).unwrap());
}

#[test]
fn goes_back_to_a_checkpoint() {
    let g = golden();
    let engine = Engine::new(&g.model).unwrap();
    // Inside a block of the indexer and at the end of one.
    for at in [1, 34, 40] {
        let mut state = engine.start();
        engine.forward(&mut state, &g.tokens[..at], Logits::Last).unwrap();
        let checkpoint = state.checkpoint();
        assert!(checkpoint.len() == at && checkpoint.bytes() < state.bytes());
        let end = engine.forward(&mut state, &g.tokens[at..], Logits::Last).unwrap();

        let mut branch = engine.branch(&state, &checkpoint);
        engine.forward(&mut branch, &[1, 2, 3], Logits::Last).unwrap();
        engine.rewind(&mut branch, &checkpoint);
        assert_eq!(engine.forward(&mut branch, &g.tokens[at..], Logits::Last).unwrap(), end);

        engine.rewind(&mut state, &checkpoint);
        assert_eq!(engine.forward(&mut state, &g.tokens[at..], Logits::Last).unwrap(), end);
        assert_eq!(state.bytes(), branch.bytes());
    }
}

#[test]
fn refuses_what_does_not_fit() {
    let g = golden();
    let engine = Engine::new(&g.model).unwrap();
    let mut state = engine.start();
    assert!(engine.forward(&mut state, &[96], Logits::Last).unwrap_err().to_string().contains("vocabulary"));
    assert!(engine.forward(&mut state, &[0; 1025], Logits::Last).unwrap_err().to_string().contains("context"));
    assert!(state.is_empty());
    assert!(engine.forward(&mut state, &[], Logits::Last).unwrap().is_empty());
}
