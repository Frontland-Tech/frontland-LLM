//! The Qwen tokenizer: byte-level BPE with the vocabulary stored in the model file.

mod bpe;
mod split;

use std::borrow::Cow;
use std::collections::HashMap;
use std::mem;

use aho_corasick::{AhoCorasick, MatchKind};
use fl_gguf::{Array, Error, Result, Value};

use bpe::Bpe;
use unicode_normalization::{UnicodeNormalization, is_nfc};

/// `tokenizer.ggml.token_type` values.
mod kind {
    pub const CONTROL: i64 = 3;
    pub const USER_DEFINED: i64 = 4;
}

/// Whether markers written in the text, such as `<|im_end|>` or `<think>`, become the token of that name.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Markers {
    /// For prompts the engine itself lays out.
    Parse,
    /// For text from users, files and tools: it cannot end a turn, and it gives the ids the model was
    /// trained on, since Qwen4's own encoder reads `<think>` in a message as ordinary text.
    AsText,
}

pub struct Tokenizer {
    bpe: Bpe,
    /// What each token writes.
    bytes: Vec<Vec<u8>>,
    control: Vec<bool>,
    /// Finds markers; pattern `i` is token `marker_ids[i]`.
    markers: AhoCorasick,
    marker_ids: Vec<u32>,
    /// Whether text is put in Unicode form NFC first (`e` + U+0301 becomes `é`).
    nfc: bool,
}

impl Tokenizer {
    /// Reads the tokenizer through a metadata lookup such as `Model::get`.
    pub fn read<'a>(get: impl Fn(&str) -> Option<&'a Value>) -> Result<Self> {
        let text = |key: &str| get(key).and_then(Value::as_str).unwrap_or("(none)");
        let (model, pre) = (text("tokenizer.ggml.model"), text("tokenizer.ggml.pre"));
        // Both split text the same way. Flash-Next files say `qwen35`, and its official tokenizer
        // normalizes; Qwen4's does not.
        let nfc = match (model, pre) {
            ("gpt2", "qwen35") => true,
            ("gpt2", "qwen4") => false,
            _ => return Err(Error::new(format!("tokenizer {model}/{pre} is not supported"))),
        };
        let array =
            |key: &str| get(key).and_then(Value::as_array).ok_or_else(|| Error::new(format!("{key} is missing")));
        let strings =
            |key: &str| array(key)?.as_strs().ok_or_else(|| Error::new(format!("{key} is not a list of strings")));
        let types = match array("tokenizer.ggml.token_type")? {
            Array::Int(v) => v.clone(),
            Array::Uint(v) => v.iter().map(|&t| t as i64).collect(),
            _ => return Err(Error::new("tokenizer.ggml.token_type is not a list of integers")),
        };
        Self::new(strings("tokenizer.ggml.tokens")?, strings("tokenizer.ggml.merges")?, &types, nfc)
    }

    /// `tokens` and `merges` are in the GPT-2 form, where every byte is written as a printable character.
    fn new(tokens: &[String], merges: &[String], types: &[i64], nfc: bool) -> Result<Self> {
        if types.len() != tokens.len() || u32::try_from(tokens.len()).is_err() {
            return Err(Error::new(format!("{} token types for {} tokens", types.len(), tokens.len())));
        }
        let unmap: HashMap<char, u8> = (0..=255u8).map(|b| (bpe::byte_char(b), b)).collect();
        let is_marker = |t: i64| t == kind::CONTROL || t == kind::USER_DEFINED;
        let bytes = tokens
            .iter()
            .zip(types)
            .map(|(token, &t)| {
                // Markers are stored as they read. So is padding a file may carry past the vocabulary.
                let mapped = if is_marker(t) { None } else { token.chars().map(|c| unmap.get(&c).copied()).collect() };
                mapped.unwrap_or_else(|| token.as_bytes().to_vec())
            })
            .collect();
        let marker_ids: Vec<u32> = (0..tokens.len() as u32)
            .filter(|&i| is_marker(types[i as usize]) && !tokens[i as usize].is_empty())
            .collect();
        let markers = AhoCorasick::builder()
            .match_kind(MatchKind::LeftmostLongest)
            .build(marker_ids.iter().map(|&id| &tokens[id as usize]))
            .map_err(|e| Error::new(format!("marker tokens: {e}")))?;
        Ok(Self {
            bpe: Bpe::new(tokens, merges)?,
            bytes,
            control: types.iter().map(|&t| t == kind::CONTROL).collect(),
            markers,
            marker_ids,
            nfc,
        })
    }

    pub fn vocab_len(&self) -> usize {
        self.bytes.len()
    }

    pub fn encode(&self, text: &str, markers: Markers) -> Vec<u32> {
        self.encode_joined(&[(text, markers)])
    }

    /// Encodes the parts as one text, in which only some may have markers: words can go across from one part to the
    /// next.
    pub fn encode_joined(&self, parts: &[(&str, Markers)]) -> Vec<u32> {
        let mut out = Vec::with_capacity(parts.iter().map(|(text, _)| text.len()).sum::<usize>() / 3);
        let plain = |s: &str, out: &mut Vec<u32>| {
            let mut words = |s: &str| split::words(s, |word| self.bpe.encode(word.as_bytes(), out));
            if self.nfc && !is_nfc(s) { words(&s.nfc().collect::<String>()) } else { words(s) }
        };
        // What came since the last marker.
        let mut pending = Cow::Borrowed("");
        for &(text, markers) in parts {
            let mut at = 0;
            if markers == Markers::Parse {
                for m in self.markers.find_iter(text) {
                    pending += &text[at..m.start()];
                    plain(&mem::take(&mut pending), &mut out);
                    out.push(self.marker_ids[m.pattern()]);
                    at = m.end();
                }
            }
            pending += &text[at..];
        }
        plain(&pending, &mut out);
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
