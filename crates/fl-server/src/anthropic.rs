//! The Anthropic API: messages, and counting their tokens.

use std::sync::Arc;

use axum::Json;
use axum::extract::State;
use axum::extract::rejection::JsonRejection;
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

/// Clients keep thinking only when it is signed. Nothing checks the signature here.
const SIGNATURE: &str = "frontland";

/// Claude Code's first line for its own service. It changes on every request, and the whole prompt comes after it, so
/// keeping it would mean reading everything again each time.
const BILLING_HEADER: &str = "x-anthropic-billing-header:";

/// A refusal in this API's form.
pub struct Error(pub Refusal);

impl<T: Into<Refusal>> From<T> for Error {
    fn from(e: T) -> Self {
        Self(e.into())
    }
}

impl Error {
    fn body(&self) -> Value {
        json!({"type": "error", "error": {"type": self.0.kind, "message": self.0.message}})
    }
}

impl IntoResponse for Error {
    fn into_response(self) -> Response {
        (self.0.status, Json(self.body())).into_response()
    }
}

type Answer = std::result::Result<Response, Error>;
type Body = std::result::Result<Json<Value>, JsonRejection>;

pub async fn count_tokens(State(app): State<Arc<App>>, body: Body) -> Answer {
    let Json(body) = body.map_err(|e| Refusal::from(e.body_text()))?;
    let tokens = prompt(&body)?.encode(&app.tokenizer, app.options.style).tokens.len();
    Ok(Json(json!({"input_tokens": tokens})).into_response())
}

pub async fn messages(State(app): State<Arc<App>>, body: Body) -> Answer {
    let Json(body) = body.map_err(|e| Refusal::from(e.body_text()))?;
    let mut prompt = prompt(&body)?;
    let choice = body.get("tool_choice").cloned().unwrap_or_default();
    let must_call = match text(&choice, "type")? {
        None | Some("auto") => None,
        Some("none") => {
            prompt.tools.clear();
            None
        }
        Some("any") => Some(MustCall::Any),
        Some("tool") => Some(MustCall::Named(text(&choice, "name")?.unwrap_or_default().into())),
        Some(other) => return Err(format!("tool_choice {other:?} is not known").into()),
    };
    check_tool(&prompt, &must_call)?;
    let stops = list(&body, "stop_sequences")?.iter().filter_map(|s| s.as_str().map(String::from)).collect();
    let thinking = body.get("thinking").unwrap_or(&Value::Null);
    let ask = Ask {
        input: Input::Chat(prompt),
        sampling: sampling(&body, &app.options.sampling)?,
        max_tokens: count(&body, "max_tokens")?,
        stops,
        thinking_budget: count(thinking, "budget_tokens")?,
        must_call,
        one_call: flag(&choice, "disable_parallel_tool_use")?.unwrap_or(false),
    };
    let stream = flag(&body, "stream")?.unwrap_or(false);

    let job = app.submit(ask)?;
    let mut writer = Writer {
        id: new_id("msg_"),
        model: app.options.model.clone(),
        prompt_tokens: job.prompt_tokens,
        blocks: 0,
        open: None,
        called: false,
    };
    if stream {
        let ping = SseEvent::default().event("ping").data(r#"{"type":"ping"}"#);
        return Ok(streamed(job.events, ping, move |event| writer.write(event)));
    }
    let whole = collect(job.events).await?;
    let mut content = Vec::new();
    if !whole.thinking.is_empty() {
        content.push(json!({"type": "thinking", "thinking": whole.thinking, "signature": SIGNATURE}));
    }
    for piece in whole.answer {
        content.push(match piece {
            Piece::Text(t) | Piece::Thinking(t) => json!({"type": "text", "text": t}),
            Piece::Call { name, arguments } => {
                writer.called = true;
                json!({"type": "tool_use", "id": new_id("toolu_"), "name": name, "input": arguments})
            }
        });
    }
    let mut message = writer.message(whole.cached);
    message["content"] = content.into();
    let (reason, stop) = writer.stop_reason(&whole.done);
    message["stop_reason"] = reason.into();
    message["stop_sequence"] = stop;
    message["usage"]["output_tokens"] = whole.done.tokens.into();
    Ok(Json(message).into_response())
}

struct Writer {
    id: String,
    model: String,
    prompt_tokens: usize,
    /// Content blocks started so far.
    blocks: usize,
    /// The kind of the block that is not finished.
    open: Option<Open>,
    called: bool,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum Open {
    Thinking,
    Text,
}

impl Writer {
    fn message(&self, cached: usize) -> Value {
        json!({
            "id": self.id, "type": "message", "role": "assistant", "model": self.model, "content": [],
            "stop_reason": null, "stop_sequence": null,
            "usage": {
                "input_tokens": self.prompt_tokens - cached,
                "cache_read_input_tokens": cached,
                "cache_creation_input_tokens": 0,
                "output_tokens": 0,
            },
        })
    }

    fn stop_reason(&self, done: &Done) -> (&'static str, Value) {
        match &done.reason {
            Reason::Length => ("max_tokens", Value::Null),
            Reason::StopString(s) => ("stop_sequence", s.as_str().into()),
            Reason::End | Reason::Call => (if self.called { "tool_use" } else { "end_turn" }, Value::Null),
        }
    }

    fn write(&mut self, event: Event) -> Vec<SseEvent> {
        let mut out = Vec::new();
        match event {
            Event::Start { cached } => {
                out.push(named(json!({"type": "message_start", "message": self.message(cached)})));
            }
            Event::Piece(Piece::Thinking(t)) => {
                self.block(Open::Thinking, &mut out);
                out.push(self.delta(json!({"type": "thinking_delta", "thinking": t})));
            }
            Event::Piece(Piece::Text(t)) => {
                self.block(Open::Text, &mut out);
                out.push(self.delta(json!({"type": "text_delta", "text": t})));
            }
            Event::Piece(Piece::Call { name, arguments }) => {
                self.called = true;
                self.close(&mut out);
                self.start(json!({"type": "tool_use", "id": new_id("toolu_"), "name": name, "input": {}}), &mut out);
                let arguments = Value::Object(arguments).to_string();
                out.push(self.delta(json!({"type": "input_json_delta", "partial_json": arguments})));
                out.push(self.stop());
            }
            Event::Done(done) => {
                self.close(&mut out);
                let (reason, stop) = self.stop_reason(&done);
                out.push(named(json!({
                    "type": "message_delta",
                    "delta": {"stop_reason": reason, "stop_sequence": stop},
                    "usage": {"output_tokens": done.tokens},
                })));
                out.push(named(json!({"type": "message_stop"})));
            }
            Event::Failed(e) => out.push(named(Error(Refusal::failed(e)).body())),
        }
        out
    }

    /// Makes the open block one of this kind.
    fn block(&mut self, kind: Open, out: &mut Vec<SseEvent>) {
        if self.open == Some(kind) {
            return;
        }
        self.close(out);
        let block = match kind {
            Open::Thinking => json!({"type": "thinking", "thinking": "", "signature": ""}),
            Open::Text => json!({"type": "text", "text": ""}),
        };
        self.start(block, out);
        self.open = Some(kind);
    }

    fn close(&mut self, out: &mut Vec<SseEvent>) {
        let Some(kind) = self.open.take() else { return };
        if kind == Open::Thinking {
            out.push(self.delta(json!({"type": "signature_delta", "signature": SIGNATURE})));
        }
        out.push(self.stop());
    }

    fn start(&mut self, block: Value, out: &mut Vec<SseEvent>) {
        out.push(named(json!({"type": "content_block_start", "index": self.blocks, "content_block": block})));
        self.blocks += 1;
    }

    fn delta(&self, delta: Value) -> SseEvent {
        named(json!({"type": "content_block_delta", "index": self.blocks - 1, "delta": delta}))
    }

    fn stop(&self) -> SseEvent {
        named(json!({"type": "content_block_stop", "index": self.blocks - 1}))
    }
}

/// An event named after its type.
fn named(v: Value) -> SseEvent {
    SseEvent::default().event(v["type"].as_str().unwrap_or_default()).data(v.to_string())
}

fn prompt(body: &Value) -> Result<Prompt> {
    let mut messages = Vec::new();
    let system = blocks(body.get("system"))?.into_iter().map(|b| only_text(&b)).collect::<Result<Vec<_>>>()?;
    let system = without_billing_header(&system.join("\n\n")).to_string();
    if !system.is_empty() {
        messages.push(Message::new(Role::System, system));
    }
    for m in list(body, "messages")? {
        message(m, &mut messages)?;
    }
    if !messages.iter().any(|m| m.role != Role::System) {
        return Err("messages is missing".to_string().into());
    }
    let mut tools = Vec::new();
    for t in list(body, "tools")? {
        let name = text(t, "name")?.unwrap_or_default();
        let Some(schema) = field(t, "input_schema") else {
            return Err(
                format!("tool {name:?} has no input_schema: tools that run on the server are not supported").into()
            );
        };
        let mut function = json!({"name": name});
        if let Some(d) = field(t, "description") {
            function["description"] = d.clone();
        }
        function["parameters"] = schema.clone();
        tools.push(Tool::new(function));
    }
    let nothing = Value::Null;
    let output = body.get("output_config").unwrap_or(&nothing);
    let effort = match text(body.get("thinking").unwrap_or(&nothing), "type")? {
        // As in Anthropic's own API: no thinking unless asked. The short requests that Claude Code makes need that.
        None | Some("disabled") => Effort::Off,
        Some(_) => text(output, "effort")?.map_or(Ok(Effort::default()), effort)?,
    };
    let continue_last = messages.last().is_some_and(|m| m.role == Role::Assistant && m.calls.is_empty());
    let mut prompt = Prompt { messages, tools, effort, continue_last };
    if let Some(format) = field(output, "format")
        && !continue_last
    {
        ask_for_json(&mut prompt, field(format, "schema"));
    }
    Ok(prompt)
}

fn without_billing_header(system: &str) -> &str {
    if !system.starts_with(BILLING_HEADER) {
        return system;
    }
    system.split_once('\n').map_or("", |(_, rest)| rest.trim_start_matches('\n'))
}

/// A message of this API can hold several of ours: results of tools and text come in the same one.
fn message(m: &Value, out: &mut Vec<Message>) -> Result<()> {
    let role = match text(m, "role")?.unwrap_or_default() {
        "user" => Role::User,
        "assistant" => Role::Assistant,
        "system" => Role::System,
        other => return Err(format!("a message has the unknown role {other:?}").into()),
    };
    let (mut texts, mut reasoning, mut calls) = (Vec::new(), String::new(), Vec::new());
    for b in blocks(m.get("content"))? {
        match text(&b, "type")? {
            Some("tool_result") => out.push(Message {
                call_id: text(&b, "tool_use_id")?.map(String::from),
                ..Message::new(Role::Tool, result_text(&b)?)
            }),
            Some("tool_use") => calls.push(Call {
                id: text(&b, "id")?.map(String::from),
                name: text(&b, "name")?.unwrap_or_default().into(),
                arguments: b.get("input").and_then(Value::as_object).cloned().unwrap_or_else(Map::new),
            }),
            Some("thinking") => reasoning.push_str(text(&b, "thinking")?.unwrap_or_default()),
            // Encrypted for another server.
            Some("redacted_thinking") => {}
            _ => texts.push(only_text(&b)?),
        }
    }
    let texts: Vec<String> = texts.into_iter().filter(|t| !t.is_empty()).collect();
    if role == Role::Assistant || !texts.is_empty() {
        out.push(Message { reasoning, calls, ..Message::new(role, texts.join("\n\n")) });
    }
    Ok(())
}

/// Content as blocks: a string is one of text.
fn blocks(content: Option<&Value>) -> Result<Vec<Value>> {
    match content {
        None | Some(Value::Null) => Ok(Vec::new()),
        Some(Value::String(s)) => Ok(vec![json!({"type": "text", "text": s})]),
        Some(Value::Array(list)) => Ok(list.clone()),
        Some(_) => Err("content must be a string or a list of blocks".to_string().into()),
    }
}

fn only_text(block: &Value) -> Result<String> {
    match text(block, "type")? {
        Some("text") => Ok(text(block, "text")?.unwrap_or_default().into()),
        other => Err(format!("content of type {} is not supported, only text is", other.unwrap_or("?")).into()),
    }
}

/// What a tool returned. The model is told of what it cannot read, since refusing would end the whole conversation.
fn result_text(result: &Value) -> Result<String> {
    let read = |b: &Value| {
        let kind = b.get("type").and_then(Value::as_str).unwrap_or("?");
        only_text(b).unwrap_or_else(|_| format!("[This result is of type {kind}, which you cannot read.]"))
    };
    Ok(blocks(result.get("content"))?.iter().map(read).collect::<Vec<_>>().join("\n\n"))
}
