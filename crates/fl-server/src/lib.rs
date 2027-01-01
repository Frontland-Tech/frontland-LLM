//! Serves a model over HTTP, as the OpenAI and Anthropic APIs do.

mod anthropic;
mod cache;
mod openai;
mod request;
mod sampler;
mod worker;

use std::io;
use std::net::{SocketAddr, TcpListener};
use std::sync::mpsc::{Receiver, Sender, channel};
use std::sync::{Arc, Mutex};

use axum::Router;
use axum::extract::{DefaultBodyLimit, Request, State};
use axum::http::{HeaderMap, StatusCode, header};
use axum::middleware::{Next, from_fn_with_state};
use axum::response::{IntoResponse, Response};
use axum::routing::{get, post};
use fl_chat::Style;
use fl_engine::{Engine, Logits};
use fl_tokenizer::Tokenizer;
use tower_http::decompression::RequestDecompressionLayer;

use request::Refusal;
pub use sampler::{Sampler, Sampling};
pub use worker::{Job, work};

/// What runs the model. The server needs no more than this, whatever the hardware is.
pub trait Backend {
    /// What the model remembers of a text.
    type State;
    /// A point that a state can go back to.
    type Checkpoint;

    fn start(&self) -> Self::State;
    /// Reads `tokens`, of which there is at least one, and returns the logits after the last.
    fn read(&self, state: &mut Self::State, tokens: &[u32]) -> Result<Vec<f32>, String>;
    fn checkpoint(&self, state: &Self::State) -> Self::Checkpoint;
    /// Takes `state` back to a checkpoint made from it, or from the state it was branched from.
    fn rewind(&self, state: &mut Self::State, to: &Self::Checkpoint);
    /// The state at a checkpoint made from `state`, which stays as it is.
    fn branch(&self, state: &Self::State, at: &Self::Checkpoint) -> Self::State;
    fn state_bytes(state: &Self::State) -> usize;
    fn checkpoint_bytes(checkpoint: &Self::Checkpoint) -> usize;
}

impl Backend for Engine<'_> {
    type State = fl_engine::State;
    type Checkpoint = fl_engine::Checkpoint;

    fn start(&self) -> Self::State {
        Engine::start(self)
    }

    fn read(&self, state: &mut Self::State, tokens: &[u32]) -> Result<Vec<f32>, String> {
        self.forward(state, tokens, Logits::Last).map_err(|e| e.to_string())
    }

    fn checkpoint(&self, state: &Self::State) -> Self::Checkpoint {
        state.checkpoint()
    }

    fn rewind(&self, state: &mut Self::State, to: &Self::Checkpoint) {
        Engine::rewind(self, state, to);
    }

    fn branch(&self, state: &Self::State, at: &Self::Checkpoint) -> Self::State {
        Engine::branch(self, state, at)
    }

    fn state_bytes(state: &Self::State) -> usize {
        state.bytes()
    }

    fn checkpoint_bytes(checkpoint: &Self::Checkpoint) -> usize {
        checkpoint.bytes()
    }
}

pub struct Options {
    /// The name that clients see.
    pub model: String,
    /// How the model lays out a conversation.
    pub style: Style,
    /// Tokens that a prompt and its reply may have together.
    pub context: usize,
    /// For requests that do not say how to pick tokens.
    pub sampling: Sampling,
    /// Asked of every request, when there is one.
    pub api_key: Option<String>,
}

struct App {
    tokenizer: Arc<Tokenizer>,
    options: Options,
    jobs: Mutex<Sender<Job>>,
}

/// Serves on `address` until it fails. `ready` gets the address, whose port is chosen when it is 0.
pub fn serve<B: Backend>(
    backend: &B,
    tokenizer: Tokenizer,
    options: Options,
    address: SocketAddr,
    cache_bytes: usize,
    ready: impl FnOnce(SocketAddr),
) -> io::Result<()> {
    if !address.ip().is_loopback() && options.api_key.is_none() {
        let e = format!("{} can be reached from other computers, so it needs an API key", address.ip());
        return Err(io::Error::new(io::ErrorKind::InvalidInput, e));
    }
    let listener = TcpListener::bind(address)?;
    listener.set_nonblocking(true)?;
    let address = listener.local_addr()?;
    let tokenizer = Arc::new(tokenizer);
    let (router, jobs) = router(tokenizer.clone(), options);
    let runtime = tokio::runtime::Builder::new_multi_thread().worker_threads(2).enable_all().build()?;
    let server = runtime.spawn(async move { axum::serve(tokio::net::TcpListener::from_std(listener)?, router).await });
    ready(address);
    // The model stays on this thread. It ends when the server, which sends the jobs, does.
    work(backend, &tokenizer, cache_bytes, jobs);
    runtime.block_on(server).map_err(io::Error::other)?
}

/// The HTTP side by itself. Someone must `work` on the jobs.
pub fn router(tokenizer: Arc<Tokenizer>, options: Options) -> (Router, Receiver<Job>) {
    let (sender, jobs) = channel();
    let app = Arc::new(App { tokenizer, options, jobs: Mutex::new(sender) });
    let router = Router::new()
        .route("/v1/models", get(openai::models))
        .route("/v1/models/{id}", get(openai::model))
        .route("/v1/chat/completions", post(openai::chat))
        .route("/v1/completions", post(openai::completion))
        .route("/v1/messages", post(anthropic::messages))
        .route("/v1/messages/count_tokens", post(anthropic::count_tokens))
        .route_layer(from_fn_with_state(app.clone(), authorize))
        .route("/", get(|| async { "frontland\n" }))
        .route("/health", get(|| async { axum::Json(serde_json::json!({"status": "ok"})) }))
        .layer(RequestDecompressionLayer::new())
        // Long conversations are large, and are all sent again on every turn. This counts the bytes of a compressed
        // request after they are decompressed.
        .layer(DefaultBodyLimit::max(64 << 20))
        .with_state(app);
    (router, jobs)
}

async fn authorize(State(app): State<Arc<App>>, request: Request, next: Next) -> Response {
    if app.options.api_key.as_ref().is_none_or(|key| has_key(request.headers(), key)) {
        return next.run(request).await;
    }
    let refusal = Refusal::new(StatusCode::UNAUTHORIZED, "authentication_error", "the API key is missing or wrong");
    if request.uri().path().starts_with("/v1/messages") {
        anthropic::Error(refusal).into_response()
    } else {
        openai::Error(refusal).into_response()
    }
}

fn has_key(headers: &HeaderMap, key: &str) -> bool {
    let bearer = headers.get(header::AUTHORIZATION).and_then(|v| v.as_bytes().strip_prefix(b"Bearer "));
    let given = bearer.or_else(|| headers.get("x-api-key").map(|v| v.as_bytes())).unwrap_or_default();
    // Takes the same time wherever the first difference is.
    given.len() == key.len() && given.iter().zip(key.as_bytes()).fold(0, |d, (a, b)| d | (a ^ b)) == 0
}
