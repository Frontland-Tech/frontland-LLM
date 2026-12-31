//! The OpenAI API: chat completions, plain completions and the list of models.

use std::sync::Arc;
use std::time::{SystemTime, UNIX_EPOCH};

use axum::Json;
use axum::extract::rejection::JsonRejection;
use axum::extract::{Path, State};
use axum::http::StatusCode;
use axum::response::sse::Event as SseEvent;
use axum::response::{IntoResponse, Response};
use fl_chat::{Call, Effort, Message, Piece, Prompt, Role, Tool};
use serde_json::{Map, Value, json};

use crate::App;
use crate::request::{
    Ask, Input, Refusal, Result, ask_for_json, check_tool, collect, count, effort, field, flag, list, new_id, sampling,
    streamed, text,
};
use crate::worker::{Done, Event, MustCall, Reason};

/// A refusal in this API's form.
pub struct Error(pub Refusal);

impl<T: Into<Refusal>> From<T> for Error {
    fn from(e: T) -> Self {
        Self(e.into())
    }
}

impl Error {
    fn body(&self) -> Value {
        let code = self.0.message.starts_with("prompt is too long").then_some("context_length_exceeded");
        json!({"error": {"message": self.0.message, "type": self.0.kind, "param": null, "code": code}})
    }
}

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (self.0.status, Json(self.body())).into_response()
    }
}

type Answer = std::result::Result<Response, Error>;
type Body = std::result::Result<Json<Value>, JsonRejection>;

pub async fn models(State(app): State<Arc<App>>) -> Response {
    Json(json!({"object": "list", "data": [describe(&app)]})).into_response()
}

pub async fn model(State(app): State<Arc<App>>, Path(id): Path<String>) -> Answer {
    if id != app.options.model {
        let message = format!("there is no model {id:?}, only {:?}", app.options.model);
        return Err(Refusal::new(StatusCode::NOT_FOUND, "not_found_error", message).into());
    }
    Ok(Json(describe(&app)).into_response())
}

fn describe(app: &App) -> Value {
    // `context_length` and `max_model_len` are how other servers and their clients call it.
    let (id, context) = (&app.options.model, app.options.context);
    json!({"id": id, "object": "model", "created": 0, "owned_by": "frontland", "display_name": id, "type": "model",
           "context_length": context, "max_model_len": context})
}

pub async fn chat(State(app): State<Arc<App>>, body: Body) -> Answer {
    let Json(body) = body.map_err(|e| Refusal::from(e.body_text()))?;
    let input = Input::Chat(prompt(&body)?);
    respond(app, &body, input).await
}

pub async fn completion(State(app): State<Arc<App>>, body: Body) -> Answer {
    let Json(body) = body.map_err(|e| Refusal::from(e.body_text()))?;
    let input = Input::Raw(text(&body, "prompt")?.unwrap_or_default().to_string());
    respond(app, &body, input).await
}

async fn respond(app: Arc<App>, body: &Value, mut input: Input) -> Answer {
    if field(body, "n").is_some_and(|n| n != 1) {
        return Err("n must be 1".to_string().into());
    }
    if field(body, "logprobs").is_some_and(|v| *v != false) {
        return Err("logprobs is not supported".to_string().into());
    }
    let mut must_call = None;
    let chat = matches!(input, Input::Chat(_));
    if let Input::Chat(prompt) = &mut input {
        must_call = tool_choice(body, prompt)?;
        check_tool(prompt, &must_call)?;
        response_format(body, prompt)?;
    }
    let stops = match field(body, "stop") {
        Some(Value::String(s)) => vec![s.clone()],
        _ => list(body, "stop")?
            .iter()
            .map(|s| s.as_str().map(String::from).ok_or("stop must hold strings".to_string()))
            .collect::<std::result::Result<_, _>>()?,
    };
    let max_tokens = count(body, "max_completion_tokens")?.or(count(body, "max_tokens")?);
    let ask = Ask {
        input,
        sampling: sampling(body, &app.options.sampling)?,
        max_tokens,
        stops,
        thinking_budget: None,
        must_call,
        one_call: flag(body, "parallel_tool_calls")? == Some(false),
    };
    let options = body.get("stream_options").cloned().unwrap_or_default();
    let with_usage = flag(&options, "include_usage")?.unwrap_or(false);
    let stream = flag(body, "stream")?.unwrap_or(false);

    let job = app.submit(ask)?;
    let mut writer = Writer {
        id: new_id(if chat { "chatcmpl-" } else { "cmpl-" }),
        created: SystemTime::now().duration_since(UNIX_EPOCH).map_or(0, |t| t.as_secs()),
        model: app.options.model.clone(),
        chat,
        with_usage,
        prompt_tokens: job.prompt_tokens,
        cached: 0,
        calls: 0,
    };
    if stream {
        let ping = SseEvent::default().comment("working");
        return Ok(streamed(job.events, ping, move |event| writer.write(event)));
    }
    let whole = collect(job.events).await?;
    writer.cached = whole.cached;
    let (mut text, mut calls) = (String::new(), Vec::new());
    for piece in whole.answer {
        match piece {
            Piece::Text(t) | Piece::Thinking(t) => text.push_str(&t),
            Piece::Call { name, arguments } => calls.push(call(&name, arguments)),
        }
    }
    writer.calls = calls.len();
    let mut choice = json!({"index": 0, "finish_reason": writer.finish_reason(&whole.done)});
    if chat {
        let mut message = json!({"role": "assistant", "content": text});
        if !whole.thinking.is_empty() {
            message["reasoning_content"] = whole.thinking.into();
        }
        if !calls.is_empty() {
            message["tool_calls"] = calls.into();
            if text.is_empty() {
                message["content"] = Value::Null;
            }
        }
        choice["message"] = message;
    } else {
        choice["text"] = text.into();
    }
    let mut out = writer.envelope(vec![choice], false);
    out["usage"] = writer.usage(&whole.done);
    Ok(Json(out).into_response())
}

struct Writer {
    id: String,
    created: u64,
    model: String,
    chat: bool,
    with_usage: bool,
    prompt_tokens: usize,
    cached: usize,
    calls: usize,
}

impl Writer {
    fn envelope(&self, choices: Vec<Value>, chunk: bool) -> Value {
        let object = match (self.chat, chunk) {
            (true, true) => "chat.completion.chunk",
            (true, false) => "chat.completion",
            (false, _) => "text_completion",
        };
        json!({"id": self.id, "object": object, "created": self.created, "model": self.model, "choices": choices})
    }

    fn usage(&self, done: &Done) -> Value {
        json!({
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": done.tokens,
            "total_tokens": self.prompt_tokens + done.tokens,
            "prompt_tokens_details": {"cached_tokens": self.cached},
            "completion_tokens_details": {"reasoning_tokens": done.thinking_tokens},
        })
    }

    fn finish_reason(&self, done: &Done) -> &'static str {
        match done.reason {
            Reason::Length => "length",
            _ if self.calls > 0 => "tool_calls",
            _ => "stop",
        }
    }

    fn delta(&self, delta: Value) -> SseEvent {
        data(&self.envelope(vec![json!({"index": 0, "delta": delta, "finish_reason": null})], true))
    }

    fn write(&mut self, event: Event) -> Vec<SseEvent> {
        match event {
            Event::Start { cached } => {
                self.cached = cached;
                if self.chat { vec![self.delta(json!({"role": "assistant", "content": ""}))] } else { Vec::new() }
            }
            Event::Piece(Piece::Text(t)) if !self.chat => {
                vec![data(&self.envelope(vec![json!({"index": 0, "text": t, "finish_reason": null})], true))]
            }
            Event::Piece(Piece::Text(t)) => vec![self.delta(json!({"content": t}))],
            Event::Piece(Piece::Thinking(t)) => vec![self.delta(json!({"reasoning_content": t}))],
            Event::Piece(Piece::Call { name, arguments }) => {
                let mut call = call(&name, arguments);
                call["index"] = self.calls.into();
                self.calls += 1;
                vec![self.delta(json!({"tool_calls": [call]}))]
            }
            Event::Done(done) => {
                let mut last = json!({"index": 0, "finish_reason": self.finish_reason(&done)});
                if self.chat {
                    last["delta"] = json!({});
                } else {
                    last["text"] = "".into();
                }
                let mut out = vec![data(&self.envelope(vec![last], true))];
                if self.with_usage {
                    let mut usage = self.envelope(Vec::new(), true);
                    usage["usage"] = self.usage(&done);
                    out.push(data(&usage));
                }
                out.push(SseEvent::default().data("[DONE]"));
                out
            }
            Event::Failed(e) => vec![data(&Error(Refusal::failed(e)).body())],
        }
    }
}

fn data(v: &Value) -> SseEvent {
    SseEvent::default().data(v.to_string())
}

fn call(name: &str, arguments: Map<String, Value>) -> Value {
    let arguments = Value::Object(arguments).to_string();
    json!({"id": new_id("call_"), "type": "function", "function": {"name": name, "arguments": arguments}})
}

fn prompt(body: &Value) -> Result<Prompt> {
    let messages = list(body, "messages")?;
    if messages.is_empty() {
        return Err("messages is missing".to_string().into());
    }
    let messages = messages.iter().map(message).collect::<Result<_>>()?;
    let tools = list(body, "tools")?.iter().map(tool).collect::<Result<_>>()?;
    Ok(Prompt { messages, tools, effort: thinking(body)?, continue_last: false })
}

fn message(m: &Value) -> Result<Message> {
    let role = match text(m, "role")?.unwrap_or_default() {
        "system" | "developer" => Role::System,
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "tool" => Role::Tool,
        other => return Err(format!("a message has the unknown role {other:?}").into()),
    };
    let reasoning = field(m, "reasoning_content").or_else(|| field(m, "reasoning"));
    Ok(Message {
        role,
        content: parts(m.get("content"))?,
        reasoning: parts(reasoning)?.concat(),
        calls: list(m, "tool_calls")?.iter().map(past_call).collect::<Result<_>>()?,
        call_id: text(m, "tool_call_id")?.map(String::from),
    })
}

fn parts(content: Option<&Value>) -> Result<Vec<String>> {
    let part = |p: &Value| match (p, p.get("type").and_then(Value::as_str), p.get("text")) {
        (Value::String(s), ..) | (_, None | Some("text"), Some(Value::String(s))) => Ok(s.clone()),
        (_, kind, _) => Err(format!("content of type {} is not supported, only text is", kind.unwrap_or("?")).into()),
    };
    match content {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![s.clone()]),
        Some(Value::Array(list)) => list.iter().map(part).collect(),
        Some(_) => Err("content must be a string or a list of parts".to_string().into()),
    }
}

fn past_call(c: &Value) -> Result<Call> {
    let function = field(c, "function").unwrap_or(c);
    let arguments = match field(function, "arguments") {
        None => Map::new(),
        Some(Value::Object(o)) => o.clone(),
        Some(Value::String(s)) if s.trim().is_empty() => Map::new(),
        Some(Value::String(s)) => {
            serde_json::from_str(s).map_err(|e| format!("the arguments of a tool call are not a JSON object: {e}"))?
        }
        Some(_) => return Err("the arguments of a tool call must be a string".to_string().into()),
    };
    let name = text(function, "name")?.unwrap_or_default().to_string();
    Ok(Call { id: text(c, "id")?.map(String::from), name, arguments })
}

fn tool(t: &Value) -> Result<Tool> {
    let function = field(t, "function").unwrap_or(t);
    if text(function, "name")?.unwrap_or_default().is_empty() {
        return Err("a tool has no function name".to_string().into());
    }
    Ok(Tool::new(function.clone()))
}

/// The amount of thinking, which clients ask for in several ways.
fn thinking(body: &Value) -> Result<Effort> {
    let nothing = Value::Null;
    let template = body.get("chat_template_kwargs").unwrap_or(&nothing);
    let reasoning = body.get("reasoning").unwrap_or(&nothing);
    let on = flag(body, "enable_thinking")?.or(flag(template, "enable_thinking")?);
    if on == Some(false) {
        return Ok(Effort::Off);
    }
    let name = text(body, "reasoning_effort")?.or(text(reasoning, "effort")?).or(text(template, "reasoning_effort")?);
    name.map_or(Ok(Effort::default()), effort)
}

fn tool_choice(body: &Value, prompt: &mut Prompt) -> Result<Option<MustCall>> {
    match field(body, "tool_choice") {
        None => Ok(None),
        Some(Value::String(s)) if s == "auto" => Ok(None),
        Some(Value::String(s)) if s == "none" => {
            prompt.tools.clear();
            Ok(None)
        }
        Some(Value::String(s)) if s == "required" => Ok(Some(MustCall::Any)),
        Some(v) => match v["function"]["name"].as_str() {
            Some(name) => Ok(Some(MustCall::Named(name.into()))),
            None => Err("tool_choice must be auto, none, required or a function".to_string().into()),
        },
    }
}

fn response_format(body: &Value, prompt: &mut Prompt) -> Result<()> {
    let Some(format) = field(body, "response_format") else { return Ok(()) };
    match text(format, "type")? {
        Some("text") => {}
        Some("json_object") => ask_for_json(prompt, None),
        Some("json_schema") => ask_for_json(prompt, Some(&format["json_schema"]["schema"])),
        other => return Err(format!("response_format {other:?} is not supported").into()),
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use fl_chat::Style;
    use fl_gguf::Gguf;
    use fl_tokenizer::{Markers, Tokenizer};

    use super::*;

    fn golden(text: &str) -> Vec<Value> {
        let cases: Vec<Value> = serde_json::from_str(text).unwrap();
        assert!(cases.len() >= 10);
        cases
    }

    /// `tests/data/chat.json` comes from the model's own encoder, by `tools/chat_golden.py`.
    #[test]
    fn same_segments_as_the_official_encoder() {
        for case in golden(include_str!("../tests/data/chat.json")) {
            let ours: Vec<Value> = prompt(&case["request"])
                .unwrap()
                .segments(Style::Qwen4)
                .into_iter()
                .map(|s| json!([s.text, s.markers == Markers::Parse]))
                .collect();
            assert_eq!(Value::Array(ours), case["segments"], "{}", case["request"]);
        }
    }

    /// `tests/data/chat-flash-next.json` comes from the template in the model's file, by the same program.
    #[test]
    fn same_text_and_tokens_as_the_template() {
        let g = Gguf::open(concat!(env!("CARGO_MANIFEST_DIR"), "/../fl-tokenizer/tests/data/golden.gguf")).unwrap();
        let tokenizer = Tokenizer::read(|k| g.get(k)).unwrap();
        for case in golden(include_str!("../tests/data/chat-flash-next.json")) {
            let (ours, text) = (prompt(&case["request"]).unwrap(), case["text"].as_str().unwrap());
            let joined: String = ours.segments(Style::FlashNext).into_iter().map(|s| s.text).collect();
            assert_eq!(joined, text, "{}", case["request"]);
            assert_eq!(ours.encode(&tokenizer, Style::FlashNext).tokens, tokenizer.encode(text, Markers::Parse));
        }
    }
}
