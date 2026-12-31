//! Reads what the model writes, token by token.

use std::mem;

use fl_tokenizer::{Decoder, Markers, Tokenizer};
use serde_json::{Map, Value};

use crate::{Tool, is_space};

/// What a prompt asks the model to write.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Plain text, given as it is written.
    Raw,
    /// An answer; `thinking` when the prompt ends inside the thinking.
    Chat { thinking: bool },
}

/// A part of the reply that is final.
#[derive(Clone, Debug, PartialEq)]
pub enum Piece {
    Thinking(String),
    Text(String),
    Call { name: String, arguments: Map<String, Value> },
}

/// A reply as it arrives.
///
/// Thinking and text come without the space around them, since the model reads them back that way in the next turn.
/// A call comes when it is complete; one that names no known tool, or is not written as a call, comes as text.
pub struct Reply {
    markers: MarkerIds,
    format: Format,
    tools: Vec<Tool>,
    at: At,
    decoder: Decoder,
    trimmer: Trimmer,
    stops: Stops,
    stopped_by: Option<String>,
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum At {
    Thinking,
    Text,
    Call,
}

struct MarkerIds {
    think: Option<u32>,
    think_end: Option<u32>,
    call: Option<u32>,
    call_end: Option<u32>,
    ends: Vec<u32>,
}

impl Reply {
    /// The reply ends before any of `stops` appears in its text.
    pub fn new(tokenizer: &Tokenizer, format: Format, tools: Vec<Tool>, stops: Vec<String>) -> Self {
        let id = |marker| match tokenizer.encode(marker, Markers::Parse)[..] {
            [id] => Some(id),
            _ => None,
        };
        let markers = MarkerIds {
            think: id("<think>"),
            think_end: id("</think>"),
            call: id("<tool_call>"),
            call_end: id("</tool_call>"),
            ends: ["<|im_end|>", "<|endoftext|>", "<|im_start|>"].into_iter().filter_map(id).collect(),
        };
        Self {
            markers,
            format,
            tools,
            at: if format == (Format::Chat { thinking: true }) { At::Thinking } else { At::Text },
            decoder: Decoder::default(),
            trimmer: Trimmer::default(),
            stops: Stops { stops: stops.into_iter().filter(|s| !s.is_empty()).collect(), held: String::new() },
            stopped_by: None,
        }
    }

    /// Whether the model is thinking.
    pub fn is_thinking(&self) -> bool {
        self.at == At::Thinking
    }

    /// The stop string that ended the reply.
    pub fn stopped_by(&self) -> Option<&str> {
        self.stopped_by.as_deref()
    }

    /// Whether `token` ends every reply.
    pub fn is_end(&self, token: u32) -> bool {
        self.markers.ends.contains(&token)
    }

    /// Takes the next token. Once a stop string appears there is nothing more to take.
    pub fn push(&mut self, tokenizer: &Tokenizer, token: u32, out: &mut Vec<Piece>) {
        if self.stopped_by.is_some() {
            return;
        }
        if self.format != Format::Raw {
            let next = match (Some(token), self.at) {
                (t, At::Text) if t == self.markers.think => Some(At::Thinking),
                (t, At::Thinking) if t == self.markers.think_end => Some(At::Text),
                (t, At::Thinking | At::Text) if t == self.markers.call => Some(At::Call),
                (t, At::Call) if t == self.markers.call_end => Some(At::Text),
                _ => None,
            };
            if let Some(next) = next {
                self.close(next == At::Text && self.at == At::Call, out);
                self.at = next;
                return;
            }
        }
        let text = self.decoder.push(tokenizer.token_bytes(token).unwrap_or_default());
        self.write(text, out);
    }

    /// Gives what was held back. A call the reply ended inside is dropped: it must not run, and is not an answer.
    pub fn finish(mut self, out: &mut Vec<Piece>) {
        if self.stopped_by.is_none() {
            self.close(false, out);
        }
    }

    /// Ends the current part.
    fn close(&mut self, call_is_complete: bool, out: &mut Vec<Piece>) {
        let rest = mem::take(&mut self.decoder).finish();
        self.write(rest, out);
        if self.at == At::Text {
            let held = mem::take(&mut self.stops.held);
            self.visible(held, out);
        }
        let trimmer = mem::take(&mut self.trimmer);
        if self.at != At::Call || !call_is_complete {
            return;
        }
        match parse_call(&trimmer.held, &self.tools) {
            Some((name, arguments)) => out.push(Piece::Call { name, arguments }),
            None => {
                let text = format!("<tool_call>{}</tool_call>", trimmer.held);
                out.push(Piece::Text(text));
            }
        }
    }

    fn write(&mut self, text: String, out: &mut Vec<Piece>) {
        match self.at {
            At::Call => self.trimmer.held.push_str(&text),
            At::Thinking => {
                let text = self.trimmer.push(&text);
                if !text.is_empty() {
                    out.push(Piece::Thinking(text));
                }
            }
            At::Text => {
                let (text, stop) = self.stops.push(&text);
                self.visible(text, out);
                self.stopped_by = stop;
            }
        }
    }

    fn visible(&mut self, text: String, out: &mut Vec<Piece>) {
        let text = if self.format == Format::Raw { text } else { self.trimmer.push(&text) };
        if !text.is_empty() {
            out.push(Piece::Text(text));
        }
    }
}

/// Drops the space around a text that arrives in pieces.
#[derive(Default)]
struct Trimmer {
    started: bool,
    /// Space that is dropped unless more text follows. Inside a call, the whole call.
    held: String,
}

impl Trimmer {
    fn push(&mut self, text: &str) -> String {
        let text = if self.started { text } else { text.trim_start_matches(is_space) };
        if text.is_empty() {
            return String::new();
        }
        self.started = true;
        let mut all = mem::take(&mut self.held) + text;
        self.held = all.split_off(all.trim_end_matches(is_space).len());
        all
    }
}

struct Stops {
    stops: Vec<String>,
    /// The end of the text, while it could be the start of a stop string.
    held: String,
}

impl Stops {
    /// Returns the text that is safe to show, and the stop string if one appeared.
    fn push(&mut self, text: &str) -> (String, Option<String>) {
        let mut all = mem::take(&mut self.held) + text;
        if let Some((at, stop)) = self.stops.iter().filter_map(|s| Some((all.find(s)?, s))).min_by_key(|(at, _)| *at) {
            all.truncate(at);
            return (all, Some(stop.clone()));
        }
        let could_start = |tail: &str| self.stops.iter().any(|s| s.starts_with(tail));
        if let Some((at, _)) = all.char_indices().find(|(at, _)| could_start(&all[*at..])) {
            self.held = all.split_off(at);
        }
        (all, None)
    }
}

/// Reads `<function=NAME>`, its parameters and `</function>`. `None` when it is not a call of one of the tools.
fn parse_call(text: &str, tools: &[Tool]) -> Option<(String, Map<String, Value>)> {
    let (name, mut rest) = text.trim_matches(is_space).strip_prefix("<function=")?.split_once('>')?;
    let tool = tools.iter().find(|t| t.name() == name)?;
    let mut arguments = Map::new();
    loop {
        rest = rest.trim_start_matches(is_space);
        let Some(parameter) = rest.strip_prefix("<parameter=") else { break };
        let (key, value) = parameter.split_once('>')?;
        let (value, after) = split_value(value)?;
        arguments.insert(key.into(), typed(value, tool.parameter(key)));
        rest = after;
    }
    (rest.trim_matches(is_space) == "</function>").then(|| (name.into(), arguments))
}

/// Splits a value from what follows its `</parameter>`. The value may contain that text too, so the end is the first
/// one that another parameter or the end of the call follows.
fn split_value(text: &str) -> Option<(&str, &str)> {
    const END: &str = "</parameter>";
    let (value, rest) = text.match_indices(END).find_map(|(at, _)| {
        let rest = &text[at + END.len()..];
        let next = rest.trim_start_matches(is_space);
        (next.starts_with("<parameter=") || next == "</function>").then_some((&text[..at], rest))
    })?;
    // One line break on each side belongs to the format, the others to the value.
    let value = value.strip_prefix("\r\n").or_else(|| value.strip_prefix('\n')).unwrap_or(value);
    let value = value.strip_suffix('\n').map_or(value, |v| v.strip_suffix('\r').unwrap_or(v));
    Some((value, rest))
}

/// The value that a parameter's text means. The format does not tell the text `5` from the number, but the schema does.
fn typed(text: &str, schema: Option<&Value>) -> Value {
    let types = schema.and_then(types_of);
    let allows = |name: &str| types.as_ref().is_some_and(|t| t.iter().any(|t| t == name));
    let string = || Value::String(text.into());
    let Ok(value) = serde_json::from_str::<Value>(text) else { return string() };
    let fits = match &value {
        Value::Null => allows("null"),
        Value::Bool(_) => allows("boolean"),
        Value::Number(_) => allows("number") || allows("integer"),
        Value::String(_) => false,
        Value::Array(_) => allows("array"),
        Value::Object(_) => allows("object"),
    };
    if fits || !allows("string") { value } else { string() }
}

/// The JSON types that a schema allows; `None` when it does not say.
fn types_of(schema: &Value) -> Option<Vec<String>> {
    if let Some(t) = schema.get("type") {
        return match t {
            Value::String(t) => Some(vec![t.clone()]),
            Value::Array(t) => Some(t.iter().filter_map(Value::as_str).map(String::from).collect()),
            _ => None,
        };
    }
    if let Some(values) = schema.get("enum").and_then(Value::as_array) {
        let name = |v: &Value| match v {
            Value::Null => "null",
            Value::Bool(_) => "boolean",
            Value::Number(_) => "number",
            Value::String(_) => "string",
            Value::Array(_) => "array",
            Value::Object(_) => "object",
        };
        return Some(values.iter().map(|v| name(v).into()).collect());
    }
    let either = ["anyOf", "oneOf"].iter().find_map(|k| schema.get(k))?.as_array()?;
    // If one alternative does not say, neither does the whole.
    either.iter().map(types_of).collect::<Option<Vec<_>>>().map(|t| t.concat())
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;

    fn tool() -> Tool {
        let properties = json!({
            "text": {"type": "string"}, "n": {"type": "integer"}, "maybe": {"type": ["string", "null"]},
            "either": {"anyOf": [{"type": "string"}, {"type": "array"}]}, "pick": {"enum": ["1", "a"]}, "any": {}
        });
        Tool::new(json!({"name": "f", "parameters": {"properties": properties}}))
    }

    fn read(parameters: &str) -> Option<Value> {
        let text = format!("\n<function=f>\n{parameters}</function>\n");
        parse_call(&text, &[tool()]).map(|(_, arguments)| Value::Object(arguments))
    }

    fn one(name: &str, value: &str) -> Value {
        read(&format!("<parameter={name}>\n{value}\n</parameter>\n")).unwrap()[name].clone()
    }

    #[test]
    fn values_have_the_type_that_the_schema_says() {
        assert_eq!(one("text", "5"), "5");
        assert_eq!(one("text", r#"{"a": 1}"#), r#"{"a": 1}"#);
        assert_eq!(one("n", "5"), 5);
        assert_eq!(one("n", "five"), "five");
        assert_eq!((one("maybe", "null"), one("maybe", "5")), (Value::Null, json!("5")));
        assert_eq!((one("either", "[1]"), one("either", "{}")), (json!([1]), json!("{}")));
        assert_eq!(one("pick", "1"), "1");
        assert_eq!((one("any", "true"), one("any", "yes"), one("unknown", "2")), (json!(true), json!("yes"), json!(2)));
    }

    #[test]
    fn values_keep_their_lines() {
        assert_eq!(one("text", "\n  a\n\n"), "\n  a\n\n");
        assert_eq!(one("text", ""), "");
        // A file about this very format.
        let nested = "<parameter=x>\n1\n</parameter>\nmore";
        let two = read(&format!("<parameter=text>\n{nested}\n</parameter>\n<parameter=n>\n1\n</parameter>\n"));
        assert_eq!(two.unwrap(), json!({"text": nested, "n": 1}));
    }

    #[test]
    fn what_is_not_a_call_is_not_read_as_one() {
        assert_eq!(read(""), Some(json!({})));
        for wrong in ["<parameter=text>\nunfinished\n", "<parameter=text", "words"] {
            assert_eq!(read(wrong), None, "{wrong}");
        }
        assert_eq!(parse_call("<function=g>\n</function>\n", &[tool()]), None);
        assert_eq!(parse_call(r#"{"name": "f"}"#, &[tool()]), None);
    }

    #[test]
    fn stops_are_found_across_pieces() {
        let mut s = Stops { stops: vec!["<fim>".into(), "é!".into()], held: String::new() };
        assert_eq!(s.push("a <f"), ("a ".into(), None));
        assert_eq!(s.push("oo> é"), ("<foo> ".into(), None));
        assert_eq!(s.push("? <fi"), ("é? ".into(), None));
        assert_eq!(s.push("m> b"), (String::new(), Some("<fim>".into())));
    }
}
