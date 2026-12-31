//! Conversations: messages to tokens in the form each model was trained on, and the tokens of a reply to thinking,
//! text and tool calls.

mod flash_next;
mod json;
mod qwen4;
mod reply;

use fl_gguf::Value as Metadata;
use fl_tokenizer::{Markers, Tokenizer};
use serde_json::{Map, Value, json};

pub use json::dumps;
pub use reply::{Format, Piece, Reply};

/// How a model lays out a conversation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Style {
    #[default]
    Qwen4,
    /// Qwen3.8-Flash-Next, and the Qwen3.5 family it comes from.
    FlashNext,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Role {
    System,
    User,
    Assistant,
    Tool,
}

/// How much the model thinks before it answers.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Effort {
    Off,
    Low,
    Medium,
    #[default]
    High,
    XHigh,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Message {
    pub role: Role,
    /// The parts of its text; each is tokenized apart.
    pub content: Vec<String>,
    /// What the assistant thought before it answered.
    pub reasoning: String,
    pub calls: Vec<Call>,
    /// For a tool's result, the call it answers.
    pub call_id: Option<String>,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Call {
    pub id: Option<String>,
    pub name: String,
    pub arguments: Map<String, Value>,
}

/// A function that the model may call.
#[derive(Clone, Debug, PartialEq)]
pub struct Tool {
    /// `{"type": "function", "function": {"name": …, "description": …, "parameters": …}}`
    definition: Value,
}

#[derive(Clone, Debug, Default)]
pub struct Prompt {
    pub messages: Vec<Message>,
    pub tools: Vec<Tool>,
    pub effort: Effort,
    /// Go on writing the last message, which is the assistant's, instead of starting a new one.
    pub continue_last: bool,
}

/// A part of a prompt. Qwen4 tokenizes each by itself.
#[derive(Clone, Debug, PartialEq)]
pub struct Segment {
    pub text: String,
    pub markers: Markers,
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Encoded {
    pub tokens: Vec<u32>,
    /// Where the turns that open the conversation (instructions, tools) end.
    pub instructions: usize,
    /// Where the last turn of the user starts.
    pub last_user: usize,
}

impl Message {
    pub fn new(role: Role, text: impl Into<String>) -> Self {
        Self { role, content: vec![text.into()], reasoning: String::new(), calls: Vec::new(), call_id: None }
    }
}

impl Tool {
    /// `function` holds `name`, and may hold `description` and `parameters`.
    pub fn new(function: Value) -> Self {
        Self { definition: json!({"type": "function", "function": function}) }
    }

    pub fn name(&self) -> &str {
        self.definition["function"]["name"].as_str().unwrap_or_default()
    }

    /// The JSON schema of one parameter.
    pub(crate) fn parameter(&self, name: &str) -> Option<&Value> {
        self.definition["function"]["parameters"]["properties"].get(name)
    }
}

impl Style {
    /// Reads it through a metadata lookup such as `Model::get`.
    pub fn read<'a>(get: impl Fn(&str) -> Option<&'a Metadata>) -> Self {
        // Qwen4 has a turn of its own for what tools return; Flash-Next puts it in a turn of the user.
        let template = get("tokenizer.chat_template").and_then(Metadata::as_str).unwrap_or_default();
        if template.contains("<tool_response>") { Style::FlashNext } else { Style::Qwen4 }
    }

    /// What cuts the thinking short.
    pub fn end_of_thinking(self) -> &'static str {
        match self {
            Style::Qwen4 => "</think>",
            Style::FlashNext => "\n</think>",
        }
    }

    /// What starts a call right after the thinking.
    pub fn call_after_thinking(self) -> &'static str {
        match self {
            Style::Qwen4 => "<tool_call>\n",
            Style::FlashNext => "\n\n<tool_call>\n",
        }
    }
}

impl Prompt {
    pub fn encode(&self, tokenizer: &Tokenizer, style: Style) -> Encoded {
        let mut out = Encoded::default();
        let mut opening = true;
        for (role, segments) in self.turns(style) {
            if opening && role != Some(Role::System) {
                opening = false;
                out.instructions = out.tokens.len();
            }
            if role == Some(Role::User) {
                out.last_user = out.tokens.len();
            }
            match style {
                Style::Qwen4 => {
                    segments.iter().for_each(|s| out.tokens.extend(tokenizer.encode(&s.text, s.markers)));
                }
                Style::FlashNext => {
                    let parts: Vec<_> = segments.iter().map(|s| (s.text.as_str(), s.markers)).collect();
                    out.tokens.extend(tokenizer.encode_joined(&parts));
                }
            }
        }
        out
    }

    pub fn segments(&self, style: Style) -> Vec<Segment> {
        self.turns(style).into_iter().flat_map(|(_, s)| s).collect()
    }

    fn turns(&self, style: Style) -> Vec<Turn> {
        match style {
            Style::Qwen4 => qwen4::turns(self),
            Style::FlashNext => flash_next::turns(self),
        }
    }
}

/// Who a turn is from, and its text. The one that the model is to write has no role.
type Turn = (Option<Role>, Vec<Segment>);

#[derive(Default)]
struct Segments(Vec<Segment>);

impl Segments {
    /// Text of the format itself.
    fn markers(&mut self, text: impl Into<String>) {
        self.push(text.into(), Markers::Parse);
    }

    /// Text from outside, which must not end a turn.
    fn text(&mut self, text: impl Into<String>) {
        self.push(text.into(), Markers::AsText);
    }

    fn push(&mut self, text: String, markers: Markers) {
        if !text.is_empty() {
            self.0.push(Segment { text, markers });
        }
    }

    /// The function and its parameters, as both formats write them.
    fn call(&mut self, call: &Call) {
        let mut body = format!("<function={}>\n", call.name);
        for (name, value) in &call.arguments {
            let value = value.as_str().map_or_else(|| dumps(value), String::from);
            body.push_str(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
        }
        self.text(body + "</function>\n");
    }
}

/// What Python's `str.strip` removes.
fn is_space(c: char) -> bool {
    c.is_whitespace() || ('\x1c'..='\x1f').contains(&c)
}

/// The parts without the space around all of them together.
fn trim_parts(parts: &[String]) -> Vec<&str> {
    let mut parts: Vec<&str> = parts.iter().map(String::as_str).collect();
    for p in parts.iter_mut() {
        *p = p.trim_start_matches(is_space);
        if !p.is_empty() {
            break;
        }
    }
    for p in parts.iter_mut().rev() {
        *p = p.trim_end_matches(is_space);
        if !p.is_empty() {
            break;
        }
    }
    parts
}

/// The messages, with each run of tool results in the order of the calls they answer. A run with a result that
/// answers no call stays as it is.
fn in_call_order(messages: &[Message]) -> Vec<&Message> {
    let mut out: Vec<&Message> = messages.iter().collect();
    let mut calls: &[Call] = &[];
    let mut i = 0;
    while i < out.len() {
        if out[i].role != Role::Tool {
            if out[i].role == Role::Assistant {
                calls = &messages[i].calls;
            }
            i += 1;
            continue;
        }
        let end = i + out[i..].iter().take_while(|m| m.role == Role::Tool).count();
        let place =
            |m: &Message| m.call_id.as_ref().and_then(|id| calls.iter().position(|c| c.id.as_ref() == Some(id)));
        if out[i..end].iter().all(|m| place(m).is_some()) {
            out[i..end].sort_by_key(|m| place(m));
        }
        i = end;
    }
    out
}
