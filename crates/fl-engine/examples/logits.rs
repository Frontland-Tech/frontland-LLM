//! Writes the logits of every token of a text as raw `f32`, to compare engines:
//! `cargo run --release --example logits -- MODEL OUT ID...`

use std::time::Instant;

use fl_engine::{Engine, Logits};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args().skip(1);
    let (Some(model), Some(out)) = (args.next(), args.next()) else {
        return Err("usage: logits MODEL OUT ID...".into());
    };
    let tokens = args.map(|a| a.parse()).collect::<Result<Vec<u32>, _>>()?;
    let model = fl_gguf::Model::open(model)?;
    let engine = Engine::new(&model)?;
    let start = Instant::now();
    let logits = engine.forward(&mut engine.start(), &tokens, Logits::All)?;
    eprintln!("{} tokens in {:.1} s", tokens.len(), start.elapsed().as_secs_f64());
    std::fs::write(out, logits.iter().flat_map(|v| v.to_le_bytes()).collect::<Vec<u8>>())?;
    Ok(())
}
