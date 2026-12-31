//! The `frontland` command line.

use std::collections::BTreeMap;
use std::io::{self, BufWriter, Write};
use std::net::{IpAddr, SocketAddr};
use std::path::PathBuf;
use std::process::ExitCode;
use std::time::Instant;

use clap::{Args, Parser, Subcommand};
use fl_chat::{Effort, Format, Message, Piece, Prompt, Reply, Role, Style};
use fl_engine::{Engine, Logits};
use fl_gguf::{DType, Model, Tensor};
use fl_model::Config;
use fl_server::{Options, Sampler, Sampling};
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
    /// Answer a prompt, on the processor and with the most likely token every time
    Run {
        /// The model; for a split model, any one of its files
        model: PathBuf,
        /// The prompt; standard input when absent
        prompt: Option<String>,
        /// Stop after this many tokens
        #[arg(long, default_value_t = 512)]
        max_tokens: usize,
        /// Answer without thinking first
        #[arg(long)]
        no_think: bool,
        /// Continue the prompt as plain text, in which markers count, rather than answer it
        #[arg(long, conflicts_with = "no_think")]
        raw: bool,
    },
    /// Answer programs over HTTP, as the OpenAI and Anthropic APIs do
    Serve(Serve),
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

#[derive(Args)]
struct Serve {
    /// The model; for a split model, any one of its files
    model: PathBuf,
    /// The address to listen on. Any but this computer's own needs an API key
    #[arg(long, default_value = "127.0.0.1")]
    host: IpAddr,
    #[arg(long, default_value_t = 8080)]
    port: u16,
    /// Ask this key of every request
    #[arg(long, env = "FRONTLAND_API_KEY", hide_env_values = true)]
    api_key: Option<String>,
    /// The model's name for clients; its own when absent
    #[arg(long)]
    name: Option<String>,
    /// Tokens that a prompt and its reply may have together
    #[arg(long, default_value_t = 131_072)]
    context: usize,
    /// Memory for past conversations; a quarter of this computer's when absent
    #[arg(long)]
    cache_mib: Option<usize>,
}

type AnyResult = Result<(), Box<dyn std::error::Error>>;

fn main() -> ExitCode {
    let mut out = BufWriter::new(io::stdout().lock());
    let result = match Cli::parse().command {
        Command::Run { model, prompt, max_tokens, no_think, raw } => run(
            &mut out,
            model,
            prompt,
            max_tokens,
            if raw { Format::Raw } else { Format::Chat { thinking: !no_think } },
        ),
        Command::Serve(args) => serve(args),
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

fn run(out: &mut impl Write, path: PathBuf, prompt: Option<String>, max_tokens: usize, format: Format) -> AnyResult {
    let model = Model::open(path)?;
    let tokenizer = Tokenizer::read(|k| model.get(k))?;
    let engine = Engine::new(&model)?;
    let text = text_or_stdin(prompt)?;
    let prompt = match format {
        Format::Raw => tokenizer.encode(&text, Markers::Parse),
        Format::Chat { thinking } => {
            let effort = if thinking { Effort::High } else { Effort::Off };
            let messages = vec![Message::new(Role::User, text.trim())];
            Prompt { messages, effort, ..Prompt::default() }.encode(&tokenizer, Style::read(|k| model.get(k))).tokens
        }
    };
    if prompt.is_empty() {
        return Err("the prompt is empty".into());
    }

    let mut state = engine.start();
    let mut reply = Reply::new(&tokenizer, format, Vec::new(), Vec::new());
    let mut sampler = Sampler::new(Sampling::default());
    let start = Instant::now();
    let mut logits = engine.forward(&mut state, &prompt, Logits::Last)?;
    let read = start.elapsed();
    let start = Instant::now();
    let mut generated = 0;
    let mut pieces = Vec::new();
    let mut thinking = false;
    let mut show = |out: &mut dyn Write, pieces: &mut Vec<Piece>| -> io::Result<()> {
        for piece in pieces.drain(..) {
            let is_thinking = matches!(piece, Piece::Thinking(_));
            if thinking && !is_thinking {
                write!(out, "\n\n---\n\n")?;
            }
            thinking = is_thinking;
            if let Piece::Thinking(text) | Piece::Text(text) = piece {
                write!(out, "{text}")?;
            }
        }
        out.flush()
    };
    while generated < max_tokens && state.len() < engine.config().context {
        let token = sampler.pick(&mut logits);
        if reply.is_end(token) {
            break;
        }
        generated += 1;
        reply.push(&tokenizer, token, &mut pieces);
        show(out, &mut pieces)?;
        logits = engine.forward(&mut state, &[token], Logits::Last)?;
    }
    reply.finish(&mut pieces);
    show(out, &mut pieces)?;
    writeln!(out)?;
    let rate = |tokens: usize, seconds: f64| tokens as f64 / seconds.max(1e-9);
    eprintln!(
        "prompt: {} tokens, {:.2} tok/s; answer: {generated} tokens, {:.2} tok/s",
        prompt.len(),
        rate(prompt.len(), read.as_secs_f64()),
        rate(generated, start.elapsed().as_secs_f64())
    );
    Ok(())
}

fn serve(args: Serve) -> AnyResult {
    let model = Model::open(args.model)?;
    let tokenizer = Tokenizer::read(|k| model.get(k))?;
    let engine = Engine::new(&model)?;
    let number = |key: &str| model.get(key).and_then(|v| v.as_f64().or_else(|| v.as_u64().map(|n| n as f64)));
    let options = Options {
        model: args.name.unwrap_or_else(|| engine.config().name.clone()),
        style: Style::read(|k| model.get(k)),
        context: args.context.min(engine.config().context),
        // What the model's makers recommend.
        sampling: Sampling {
            temperature: number("general.sampling.temp").unwrap_or(1.0) as f32,
            top_k: number("general.sampling.top_k").unwrap_or(0.0) as usize,
            top_p: number("general.sampling.top_p").unwrap_or(1.0) as f32,
            min_p: number("general.sampling.min_p").unwrap_or(0.0) as f32,
            ..Sampling::default()
        },
        api_key: args.api_key.filter(|k| !k.is_empty()),
    };
    let memory: u64 = fl_cpu::numa_nodes().iter().map(|n| n.memory_bytes).sum();
    let cache = args.cache_mib.map_or(memory as usize / 4, |mib| mib << 20);
    let about =
        format!("{}, context {}, conversation cache {:.1} GiB", options.model, options.context, cache as f64 / GIB);
    fl_server::serve(&engine, tokenizer, options, SocketAddr::new(args.host, args.port), cache, |address| {
        eprintln!("{about}\nServing on http://{address}");
    })?;
    Ok(())
}

fn text_or_stdin(text: Option<String>) -> io::Result<String> {
    match text {
        Some(t) => Ok(t),
        None => io::read_to_string(io::stdin()),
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
    let text = text_or_stdin(text)?;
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
