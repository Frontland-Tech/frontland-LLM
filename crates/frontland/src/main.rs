//! The `frontland` command line.

use std::collections::BTreeMap;
use std::io::{self, BufWriter, Read, Write};
use std::path::PathBuf;
use std::process::ExitCode;

use clap::{Parser, Subcommand};
use fl_gguf::{DType, Model, Tensor};
use fl_model::Config;
use fl_tokenizer::{Markers, Tokenizer};

const GIB: f64 = (1u64 << 30) as f64;

#[derive(Parser)]
#[command(version, about = "Runs AI models on this computer")]
struct Cli {
    #[command(subcommand)]
    command: Command,
}

#[derive(Subcommand)]
enum Command {
    /// Show what this computer offers
    Doctor,
    /// Show what a GGUF model file holds
    Inspect {
        /// The model; for a split model, any one of its files
        model: PathBuf,
        /// List every tensor
        #[arg(long)]
        tensors: bool,
        /// List all metadata
        #[arg(long)]
        metadata: bool,
    },
    /// Print the token ids of a text
    Tokenize {
        /// A GGUF file with the vocabulary
        model: PathBuf,
        /// The text; standard input when absent
        text: Option<String>,
        /// Read markers such as <|im_end|> and <think> as ordinary text
        #[arg(long)]
        no_markers: bool,
        /// Show the text of each token too
        #[arg(long)]
        pieces: bool,
    },
}

type AnyResult = Result<(), Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    let mut out = BufWriter::new(io::stdout().lock());
    let result = match Cli::parse().command {
        Command::Doctor => doctor(&mut out),
        Command::Inspect { model, tensors, metadata } => inspect(&mut out, model, tensors, metadata),
        Command::Tokenize { model, text, no_markers, pieces } => tokenize(&mut out, model, text, no_markers, pieces),
    }
    .and_then(|()| Ok(out.flush()?));
    match result {
        Ok(()) => ExitCode::SUCCESS,
        // The reader has seen enough (`frontland inspect … | head`).
        Err(e) if e.downcast_ref::<io::Error>().is_some_and(|e| e.kind() == io::ErrorKind::BrokenPipe) => {
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("frontland: {e}");
            ExitCode::FAILURE
        }
    }
}

fn doctor(out: &mut impl Write) -> AnyResult {
    writeln!(out, "Processor     {}", fl_cpu::model_name().as_deref().unwrap_or("unknown"))?;
    writeln!(out, "Kernels       {}", fl_cpu::Isa::detect().name())?;
    for n in fl_cpu::numa_nodes() {
        writeln!(out, "NUMA node {:<3} {} threads, {:.1} GiB", n.id, n.cpus.len(), n.memory_bytes as f64 / GIB)?;
    }
    Ok(())
}

fn inspect(out: &mut impl Write, path: PathBuf, tensors: bool, metadata: bool) -> AnyResult {
    let model = Model::open(path)?;
    for f in model.files() {
        writeln!(
            out,
            "{}  GGUF v{}, {} tensors, {:.2} GiB",
            f.path().display(),
            f.version(),
            f.tensors().len(),
            f.file_bytes() as f64 / GIB
        )?;
    }

    match Config::read(|k| model.get(k)) {
        Ok(c) => summary(out, &c)?,
        Err(e) => writeln!(out, "\nThis engine cannot run it: {e}")?,
    }

    let mut types: BTreeMap<DType, (usize, u64)> = BTreeMap::new();
    for t in model.tensors() {
        let entry = types.entry(t.dtype).or_default();
        entry.0 += 1;
        entry.1 += t.n_bytes;
    }
    writeln!(out, "\n{:<9}{:>8}{:>12}", "Type", "Tensors", "GiB")?;
    for (t, (count, bytes)) in types {
        writeln!(out, "{t:<9}{count:>8}{:>12.3}", bytes as f64 / GIB)?;
    }

    if metadata {
        writeln!(out)?;
        for (key, value) in model.files().iter().flat_map(|f| f.metadata()) {
            writeln!(out, "{key} = {value}")?;
        }
    }
    if tensors {
        writeln!(out)?;
        for Tensor { name, dims, dtype, n_bytes, .. } in model.tensors() {
            writeln!(out, "{name:<44} {dtype:<8} {dims:?}  {n_bytes} bytes")?;
        }
    }
    Ok(())
}

fn summary(out: &mut impl Write, c: &Config) -> io::Result<()> {
    let (a, e) = (&c.attention, &c.experts);
    writeln!(out, "\n{}", c.name)?;
    writeln!(
        out,
        "  layers      {} ({} attention, {} DeltaNet), {} for drafting",
        c.layers.len(),
        c.attention_layers(),
        c.layers.len() - c.attention_layers(),
        c.mtp_layers
    )?;
    writeln!(out, "  embedding   {}, {} streams", c.embedding, c.hyper.streams)?;
    writeln!(out, "  attention   {} heads, {} key/value heads, {} wide", a.heads, a.kv_heads, a.head_dim)?;
    writeln!(out, "  experts     {} per layer, {} used, {} wide", e.count, e.used, e.hidden)?;
    writeln!(out, "  context     {}", c.context)
}

fn tokenize(out: &mut impl Write, path: PathBuf, text: Option<String>, no_markers: bool, pieces: bool) -> AnyResult {
    let model = Model::open(path)?;
    let tokenizer = Tokenizer::read(|k| model.get(k))?;
    let text = match text {
        Some(t) => t,
        None => {
            let mut s = String::new();
            io::stdin().read_to_string(&mut s)?;
            s
        }
    };
    let ids = tokenizer.encode(&text, if no_markers { Markers::AsText } else { Markers::Parse });
    for id in ids {
        if pieces {
            let bytes = tokenizer.token_bytes(id).unwrap_or_default();
            writeln!(out, "{id}\t{:?}", String::from_utf8_lossy(bytes))?;
        } else {
            writeln!(out, "{id}")?;
        }
    }
    Ok(())
}
