//! The Qwen tokenizer: byte-level BPE with the vocabulary stored in the model file.

mod bpe;
mod split;

use std::collections::HashMap;

use aho_corasick::{AhoCorasick, MatchKind};
use fl_gguf::{Array, Error, Result, Value};

use bpe::Bpe;

/// `tokenizer.ggml.pre` values that use the Qwen splitting rule. The published qwen4exp files say `qwen35`.
const PRE: &[&str] = &["qwen35", "qwen4"];

/// `tokenizer.ggml.token_type` values.
mod kind {
    pub const CONTROL: i64 = 3;
    pub const USER_DEFINED: i64 = 4;
}

/// Whether control tokens written in the text, such as `<|im_end|>`, become that token.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Control {
    /// For prompts the engine itself lays out.
    Parse,
    /// For text from users, files and tools, which must not be able to end a turn.
    AsText,
}

pub struct Tokenizer {
    bpe: Bpe,
    /// What each token writes.
    bytes: Vec<Vec<u8>>,
    control: Vec<bool>,
    /// Matches added tokens: `.0` all of them, `.1` only those that are not control tokens.
    added: (Added, Added),
}

struct Added {
    find: AhoCorasick,
    ids: Vec<u32>,
}

impl Added {
    fn new(tokens: &[String], ids: Vec<u32>) -> Result<Self> {
        let find = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(ids.iter().map(|&id| &tokens[id as usize]))
            .map_err(|e| Error::new(format!("added tokens: {e}")))?;
        Ok(Self { find, ids })
    }
}

impl Tokenizer {
    /// Reads the tokenizer through a metadata lookup such as `Model::get`.
    pub fn read<'a>(get: impl Fn(&str) -> Option<&'a Value>) -> Result<Self> {
        let text = |key: &str| get(key).and_then(Value::as_str).unwrap_or("(none)");
        let (model, pre) = (text("tokenizer.ggml.model"), text("tokenizer.ggml.pre"));
        if model != "gpt2" || !PRE.contains(&pre) {
            return Err(Error::new(format!("tokenizer {model}/{pre} is not supported")));
        }
        let array =
            |key: &str| get(key).and_then(Value::as_array).ok_or_else(|| Error::new(format!("{key} is missing")));
        let strings =
            |key: &str| array(key)?.as_strs().ok_or_else(|| Error::new(format!("{key} is not a list of strings")));
        let types = match array("tokenizer.ggml.token_type")? {
            Array::Int(v) => v.clone(),
            Array::Uint(v) => v.iter().map(|&t| t as i64).collect(),
            _ => return Err(Error::new("tokenizer.ggml.token_type is not a list of integers")),
        };
        Self::new(strings("tokenizer.ggml.tokens")?, strings("tokenizer.ggml.merges")?, &types)
    }

    /// `tokens` and `merges` are in the GPT-2 form, where every byte is written as a printable character.
    pub fn new(tokens: &[String], merges: &[String], types: &[i64]) -> Result<Self> {
        if types.len() != tokens.len() || u32::try_from(tokens.len()).is_err() {
            return Err(Error::new(format!("{} token types for {} tokens", types.len(), tokens.len())));
        }
        let unmap: HashMap<char, u8> = (0..=255u8).map(|b| (bpe::byte_char(b), b)).collect();
        let is_added = |t: i64| t == kind::CONTROL || t == kind::USER_DEFINED;
        let bytes = tokens
            .iter()
            .zip(types)
            .map(|(token, &t)| {
                // Added tokens are stored as they read. So is padding a file may carry past the vocabulary.
                let mapped = if is_added(t) { None } else { token.chars().map(|c| unmap.get(&c).copied()).collect() };
                mapped.unwrap_or_else(|| token.as_bytes().to_vec())
            })
            .collect();
        let ids_where = |keep: &dyn Fn(i64) -> bool| {
            (0..tokens.len() as u32).filter(|&i| keep(types[i as usize]) && !tokens[i as usize].is_empty()).collect()
        };
        Ok(Self {
            bpe: Bpe::new(tokens, merges)?,
            bytes,
            control: types.iter().map(|&t| t == kind::CONTROL).collect(),
            added: (
                Added::new(tokens, ids_where(&is_added))?,
                Added::new(tokens, ids_where(&|t| t == kind::USER_DEFINED))?,
            ),
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.bytes.len()
    }

    pub fn encode(&self, text: &str, control: Control) -> Vec<u32> {
        let added = match control {
            Control::Parse => &self.added.0,
            Control::AsText => &self.added.1,
        };
        let mut out = Vec::with_capacity(text.len() / 3);
        let plain = |s: &str, out: &mut Vec<u32>| split::words(s, |word| self.bpe.encode(word.as_bytes(), out));
        let mut at = 0;
        for m in added.find.find_iter(text) {
            plain(&text[at..m.start()], &mut out);
            out.push(added.ids[m.pattern()]);
            at = m.end();
        }
        plain(&text[at..], &mut out);
        out
    }

    /// The bytes a token writes. They may be part of a character; `Decoder` joins them.
    pub fn token_bytes(&self, id: u32) -> Option<&[u8]> {
        self.bytes.get(id as usize).map(Vec::as_slice)
    }

    pub fn is_control(&self, id: u32) -> bool {
        self.control.get(id as usize).copied().unwrap_or(false)
    }

    /// Decodes a whole sequence. Unknown ids write nothing; invalid UTF-8 becomes U+FFFD.
    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().filter_map(|&id| self.token_bytes(id)).flatten().copied().collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

/// Turns a stream of token bytes into text, holding back characters that are not complete yet.
#[derive(Default)]
pub struct Decoder {
    pending: Vec<u8>,
}

impl Decoder {
    pub fn push(&mut self, bytes: &[u8]) -> String {
        self.pending.extend_from_slice(bytes);
        let mut out = String::new();
        let mut done = 0;
        for chunk in self.pending.utf8_chunks() {
            out.push_str(chunk.valid());
            done += chunk.valid().len();
            let bad = chunk.invalid();
            // An invalid tail that could still become a character waits for the next token.
            if done + bad.len() == self.pending.len() && is_incomplete(bad) {
                break;
            }
            if !bad.is_empty() {
                out.push(char::REPLACEMENT_CHARACTER);
                done += bad.len();
            }
        }
        self.pending.drain(..done);
        out
    }

    /// Ends the stream: what is left of an unfinished character becomes U+FFFD.
    pub fn finish(self) -> String {
        String::from_utf8_lossy(&self.pending).into_owned()
    }
}

/// Whether these bytes are a proper start of one longer UTF-8 character.
fn is_incomplete(bytes: &[u8]) -> bool {
    !bytes.is_empty() && std::str::from_utf8(bytes).is_err_and(|e| e.error_len().is_none())
}
