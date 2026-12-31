//! Qwen4's conversation format: messages to tokens, and the tokens of a reply to thinking, text and tool calls.
//!
//! It follows the model's official `encoding_qwen4.py`, down to which pieces of text are tokenized apart.

mod json;
mod reply;

use fl_tokenizer::{Markers, Tokenizer};
use serde_json::{Map, Value, json};

pub use json::dumps;
pub use reply::{Format, Piece, Reply};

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

/// Text to be tokenized by itself.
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

impl Effort {
    fn name(self) -> &'static str {
        match self {
            Effort::Off => "off",
            Effort::Low => "low",
            Effort::High => "high",
            Effort::XHigh => "xhigh",
        }
    }
}

impl Prompt {
    pub fn encode(&self, tokenizer: &Tokenizer) -> Encoded {
        let mut out = Encoded::default();
        let mut opening = true;
        for (role, segments) in self.turns() {
            if opening && role != Some(Role::System) {
                opening = false;
                out.instructions = out.tokens.len();
            }
            if role == Some(Role::User) {
                out.last_user = out.tokens.len();
            }
            for s in segments {
                out.tokens.extend(tokenizer.encode(&s.text, s.markers));
            }
        }
        out
    }

    pub fn segments(&self) -> Vec<Segment> {
        self.turns().into_iter().flat_map(|(_, s)| s).collect()
    }

    /// The segments of each turn; the one that the model is to write has no role.
    fn turns(&self) -> Vec<(Option<Role>, Vec<Segment>)> {
        let mut turns = Vec::new();
        // The effort is always said, so there is always a system turn first for the tools to join.
        let mut s = Segments::default();
        s.markers("<|im_start|>system\n");
        s.text(format!("Reasoning effort is set to {}.", self.effort.name()));
        if !self.tools.is_empty() {
            s.markers("\n\n");
            s.tools(&self.tools);
        }
        s.markers("<|im_end|>\n");
        turns.push((Some(Role::System), s.0));

        let messages = in_call_order(&self.messages);
        for (i, m) in messages.iter().enumerate() {
            let mut s = Segments::default();
            if self.continue_last && i + 1 == messages.len() && m.role == Role::Assistant {
                s.assistant(m);
                turns.push((None, s.0));
                return turns;
            }
            match m.role {
                Role::System | Role::User => {
                    let name = if m.role == Role::System { "system" } else { "user" };
                    s.markers(format!("<|im_start|>{name}\n"));
                    m.content.iter().for_each(|part| s.text(part));
                    s.markers("<|im_end|>\n");
                }
                Role::Tool => {
                    s.markers("<|im_start|>tool\n");
                    m.content.iter().for_each(|part| s.text(part));
                    s.markers("\n<|im_end|>\n");
                }
                Role::Assistant => {
                    s.assistant(m);
                    s.markers("<|im_end|>");
                    s.markers("\n");
                }
            }
            turns.push((Some(m.role), s.0));
        }

        let mut s = Segments::default();
        s.markers("<|im_start|>assistant\n");
        s.markers("<think>");
        if self.effort == Effort::Off {
            s.markers("</think>");
        }
        turns.push((None, s.0));
        turns
    }
}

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

    fn tools(&mut self, tools: &[Tool]) {
        self.markers(
            "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n\
             You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n",
        );
        for t in tools {
            self.text(dumps(&t.definition));
            self.markers("\n");
        }
        self.markers("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
        self.markers("<tool_call>\n");
        self.text(
            "<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n",
        );
        self.markers("</tool_call>");
    }

    /// All but the end of the turn.
    fn assistant(&mut self, m: &Message) {
        self.markers("<|im_start|>assistant\n");
        self.markers("<think>");
        self.text(m.reasoning.trim_matches(is_space));
        self.markers("</think>");
        for part in trim_parts(&m.content) {
            self.text(part);
        }
        for call in &m.calls {
            self.markers("<tool_call>\n");
            let mut body = format!("<function={}>\n", call.name);
            for (name, value) in &call.arguments {
                let value = value.as_str().map_or_else(|| dumps(value), String::from);
                body.push_str(&format!("<parameter={name}>\n{value}\n</parameter>\n"));
            }
            self.text(body + "</function>\n");
            self.markers("</tool_call>");
        }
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
