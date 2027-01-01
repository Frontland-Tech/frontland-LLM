//! What both APIs share: reading fields, handing a job to the model and collecting its reply.

use std::convert::Infallible;
use std::hash::{BuildHasher, RandomState};
use std::time::Duration;

use axum::http::StatusCode;
use axum::response::sse::{Event as SseEvent, KeepAlive, Sse};
use axum::response::{IntoResponse, Response};
use fl_chat::{Effort, Encoded, Format, Message, Piece, Prompt, Reply, Role};
use fl_tokenizer::Markers;
use futures_util::{StreamExt, stream};
use serde_json::Value;
use tokio::sync::mpsc::{UnboundedReceiver, unbounded_channel};
use tokio_stream::wrappers::UnboundedReceiverStream;

use crate::worker::{Done, Event, MustCall};
use crate::{App, Job, Sampling};

/// Why a request is not served.
#[derive(Debug)]
pub struct Refusal {
    pub status: StatusCode,
    pub kind: &'static str,
    pub message: String,
}

impl Refusal {
    pub fn new(status: StatusCode, kind: &'static str, message: impl Into<String>) -> Self {
        Self { status, kind, message: message.into() }
    }

    pub fn failed(message: impl Into<String>) -> Self {
        Self::new(StatusCode::INTERNAL_SERVER_ERROR, "api_error", message)
    }
}

/// The request itself is wrong.
impl From<String> for Refusal {
    fn from(message: String) -> Self {
        Self::new(StatusCode::BAD_REQUEST, "invalid_request_error", message)
    }
}

pub type Result<T> = std::result::Result<T, Refusal>;

/// A request, whichever API it came by.
pub struct Ask {
    pub input: Input,
    pub sampling: Sampling,
    pub max_tokens: Option<usize>,
    pub stops: Vec<String>,
    pub thinking_budget: Option<usize>,
    pub must_call: Option<MustCall>,
    pub one_call: bool,
}

pub enum Input {
    Raw(String),
    Chat(Prompt),
}

pub struct Submitted {
    pub prompt_tokens: usize,
    pub events: UnboundedReceiver<Event>,
}

impl App {
    pub fn submit(&self, ask: Ask) -> Result<Submitted> {
        let (encoded, format, tools) = match ask.input {
            Input::Raw(text) => {
                let tokens = self.tokenizer.encode(&text, Markers::Parse);
                (Encoded { tokens, ..Encoded::default() }, Format::Raw, Vec::new())
            }
            Input::Chat(prompt) => {
                let thinking = prompt.effort != Effort::Off && !prompt.continue_last;
                (prompt.encode(&self.tokenizer, self.options.style), Format::Chat { thinking }, prompt.tools)
            }
        };
        let prompt_tokens = encoded.tokens.len();
        if prompt_tokens == 0 {
            return Err("the prompt is empty".to_string().into());
        }
        let room = self.options.context.saturating_sub(prompt_tokens);
        if room == 0 {
            // Claude Code looks for these words, and then shortens the conversation.
            let max = self.options.context;
            return Err(format!("prompt is too long: {prompt_tokens} tokens > {max} maximum").into());
        }
        let (sender, events) = unbounded_channel();
        let job = Job {
            prompt: encoded.tokens,
            checkpoints: vec![encoded.instructions, encoded.last_user],
            style: self.options.style,
            reply: Reply::new(&self.tokenizer, format, tools, ask.stops),
            sampling: ask.sampling,
            max_tokens: ask.max_tokens.unwrap_or(room).min(room),
            thinking_budget: ask.thinking_budget,
            must_call: ask.must_call,
            one_call: ask.one_call,
            events: sender,
        };
        let jobs = self.jobs.lock().unwrap_or_else(|e| e.into_inner());
        jobs.send(job).map_err(|_| Refusal::failed("the model is not running"))?;
        Ok(Submitted { prompt_tokens, events })
    }
}

pub struct Whole {
    pub cached: usize,
    pub thinking: String,
    /// Text and calls, in order.
    pub answer: Vec<Piece>,
    pub done: Done,
}

/// Waits for the whole reply.
pub async fn collect(mut events: UnboundedReceiver<Event>) -> Result<Whole> {
    let (mut cached, mut thinking, mut answer) = (0, String::new(), Vec::new());
    while let Some(event) = events.recv().await {
        match event {
            Event::Start { cached: n } => cached = n,
            Event::Piece(Piece::Thinking(t)) => thinking.push_str(&t),
            Event::Piece(Piece::Text(t)) => match answer.last_mut() {
                Some(Piece::Text(all)) => all.push_str(&t),
                _ => answer.push(Piece::Text(t)),
            },
            Event::Piece(call) => answer.push(call),
            Event::Done(done) => return Ok(Whole { cached, thinking, answer, done }),
            Event::Failed(e) => return Err(Refusal::failed(e)),
        }
    }
    Err(Refusal::failed("the model stopped"))
}

/// Writes a reply as it arrives. `write` gets `Failed` if the model stops before the end.
pub fn streamed(
    events: UnboundedReceiver<Event>,
    ping: SseEvent,
    mut write: impl FnMut(Event) -> Vec<SseEvent> + Send + 'static,
) -> Response {
    let stopped = stream::once(async { Event::Failed("the model stopped".into()) });
    let mut ended = false;
    let events = UnboundedReceiverStream::new(events).chain(stopped).flat_map(move |event| {
        let skip = ended;
        ended |= matches!(event, Event::Done(_) | Event::Failed(_));
        let out = if skip { Vec::new() } else { write(event) };
        stream::iter(out.into_iter().map(Ok::<_, Infallible>))
    });
    // A long prompt takes minutes on slow hardware, and clients give up on a silent connection.
    let keep_alive = KeepAlive::new().interval(Duration::from_secs(5)).event(ping);
    Sse::new(events).keep_alive(keep_alive).into_response()
}

/// An identifier that no other reply has.
pub fn new_id(prefix: &str) -> String {
    let random = || RandomState::new().hash_one(prefix);
    format!("{prefix}{:016x}{:08x}", random(), random() as u32)
}

/// A field of the request's body; `null` is the same as none.
pub fn field<'a>(v: &'a Value, name: &str) -> Option<&'a Value> {
    v.get(name).filter(|v| !v.is_null())
}

pub fn text<'a>(v: &'a Value, name: &str) -> Result<Option<&'a str>> {
    field(v, name).map(|v| v.as_str().ok_or_else(|| format!("{name} must be a string").into())).transpose()
}

pub fn flag(v: &Value, name: &str) -> Result<Option<bool>> {
    field(v, name).map(|v| v.as_bool().ok_or_else(|| format!("{name} must be true or false").into())).transpose()
}

pub fn list<'a>(v: &'a Value, name: &str) -> Result<&'a [Value]> {
    field(v, name).map_or(Ok(&[]), |v| v.as_array().map(Vec::as_slice).ok_or(format!("{name} must be a list").into()))
}

/// A whole number from 1 up.
pub fn count(v: &Value, name: &str) -> Result<Option<usize>> {
    let positive = |v: &Value| v.as_u64().filter(|&n| n > 0).map(|n| usize::try_from(n).unwrap_or(usize::MAX));
    field(v, name).map(|v| positive(v).ok_or(format!("{name} must be a whole number above 0").into())).transpose()
}

fn number(v: &Value, name: &str, min: f64, max: f64) -> Result<Option<f32>> {
    let within = |v: &Value| v.as_f64().filter(|n| (min..=max).contains(n)).map(|n| n as f32);
    field(v, name).map(|v| within(v).ok_or(format!("{name} must be a number from {min} to {max}").into())).transpose()
}

/// The fields that both APIs name the same, and those of llama.cpp and vLLM.
pub fn sampling(body: &Value, default: &Sampling) -> Result<Sampling> {
    let mut s = default.clone();
    s.temperature = number(body, "temperature", 0.0, 100.0)?.unwrap_or(s.temperature);
    s.top_p = number(body, "top_p", 0.0, 1.0)?.unwrap_or(s.top_p);
    s.min_p = number(body, "min_p", 0.0, 1.0)?.unwrap_or(s.min_p);
    s.presence_penalty = number(body, "presence_penalty", -2.0, 2.0)?.unwrap_or(s.presence_penalty);
    s.frequency_penalty = number(body, "frequency_penalty", -2.0, 2.0)?.unwrap_or(s.frequency_penalty);
    if let Some(k) = field(body, "top_k") {
        // Some clients write -1 for all.
        let k = k.as_i64().filter(|&k| k >= -1).ok_or("top_k must be a whole number".to_string())?;
        s.top_k = usize::try_from(k).unwrap_or(0);
    }
    if let Some(seed) = field(body, "seed") {
        let seed = seed.as_i64().ok_or("seed must be a whole number".to_string())?;
        // Some clients write -1 for any.
        s.seed = (seed != -1).then_some(seed as u64);
    }
    if let Some(bias) = field(body, "logit_bias") {
        let wrong = || "logit_bias must give a number for each token id".to_string();
        let each = bias.as_object().ok_or_else(wrong)?.iter();
        let read = each.map(|(token, v)| Some((token.parse().ok()?, v.as_f64()? as f32)));
        s.bias = read.collect::<Option<_>>().ok_or_else(wrong)?;
    }
    Ok(s)
}

/// The names that the two APIs, and the model, give to amounts of thinking.
pub fn effort(name: &str) -> Result<Effort> {
    Ok(match name {
        "none" | "off" => Effort::Off,
        "minimal" | "low" => Effort::Low,
        "medium" => Effort::Medium,
        "high" => Effort::High,
        "xhigh" | "max" => Effort::XHigh,
        _ => return Err(format!("reasoning effort {name:?} is not known: use none, low, medium, high or xhigh").into()),
    })
}

/// Asks for an answer in JSON. The model is told to, but nothing makes it.
pub fn ask_for_json(prompt: &mut Prompt, schema: Option<&Value>) {
    let mut text = "Answer with one JSON value and nothing else: no explanation and no code fence.".to_string();
    if let Some(schema) = schema {
        text += &format!(" It must follow this JSON schema:\n{}", fl_chat::dumps(schema));
    }
    // At the end, so that the conversation before it stays the same.
    prompt.messages.push(Message::new(Role::System, text));
}

/// The end of the request must name one of its tools, if it names one.
pub fn check_tool(prompt: &Prompt, call: &Option<MustCall>) -> Result<()> {
    match call {
        Some(_) if prompt.tools.is_empty() => {
            Err("tool_choice asks for a call, but there are no tools".to_string().into())
        }
        Some(MustCall::Named(name)) if !prompt.tools.iter().any(|t| t.name() == name) => {
            Err(format!("tool_choice names {name:?}, which is not one of the tools").into())
        }
        _ => Ok(()),
    }
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    #[test]
    fn a_seed_of_minus_one_is_any() {
        let default = Sampling { seed: Some(1), ..Sampling::default() };
        let seed = |body| sampling(&body, &default).ok().unwrap().seed;
        assert_eq!(seed(json!({"seed": 7})), Some(7));
        assert_eq!(seed(json!({"seed": -1})), None);
        assert_eq!(seed(json!({})), Some(1));
    }
}
