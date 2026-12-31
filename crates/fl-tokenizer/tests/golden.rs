use fl_gguf::{Array, Gguf, Value};
use fl_tokenizer::{Decoder, Markers, Tokenizer};

fn golden() -> Gguf {
    // FL_TOKENIZER_GOLDEN checks a larger file made by tools/tokenizer_golden.py.
    let path = std::env::var("FL_TOKENIZER_GOLDEN")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/golden.gguf").into());
    Gguf::open(path).unwrap()
}

fn tokenizer(g: &Gguf) -> Tokenizer {
    Tokenizer::read(|k| g.get(k)).unwrap()
}

/// The ids Hugging Face's `tokenizers` gives, with and without the marker tokens and NFC.
#[test]
fn same_ids_as_hugging_face() {
    let g = golden();
    let array = |k: &str| g.get(k).and_then(Value::as_array).unwrap();
    let texts = array("test.texts").as_strs().unwrap();
    assert!(texts.len() > 400);
    for pre in ["qwen4", "qwen35"] {
        let name = Value::Str(pre.into());
        let t = Tokenizer::read(|k| if k == "tokenizer.ggml.pre" { Some(&name) } else { g.get(k) }).unwrap();
        for (markers, set) in [(Markers::Parse, "parsed"), (Markers::AsText, "plain")] {
            let ids = array(&format!("test.{pre}.{set}.ids")).to_u64s().unwrap();
            let mut ids = ids.iter().map(|&i| i as u32);
            for (text, n) in texts.iter().zip(array(&format!("test.{pre}.{set}.lengths")).to_u64s().unwrap()) {
                let expected: Vec<u32> = ids.by_ref().take(n as usize).collect();
                assert_eq!(t.encode(text, markers), expected, "{pre} {markers:?} {text:?}");
            }
        }
    }
}

#[test]
fn decoding_gives_the_text_back() {
    let g = golden();
    let t = tokenizer(&g);
    for text in g.get("test.texts").and_then(Value::as_array).and_then(Array::as_strs).unwrap() {
        for markers in [Markers::Parse, Markers::AsText] {
            let ids = t.encode(text, markers);
            assert_eq!(&t.decode(&ids), text);
            let mut d = Decoder::default();
            let mut streamed: String = ids.iter().map(|&id| d.push(t.token_bytes(id).unwrap())).collect();
            streamed += &d.finish();
            assert_eq!(&streamed, text);
        }
    }
}

/// One enormous word must not take quadratic time.
#[test]
fn long_words() {
    let g = golden();
    let t = tokenizer(&g);
    for text in ["a".repeat(1 << 20), " ".repeat(1 << 20), "ab".repeat(1 << 19)] {
        assert_eq!(t.decode(&t.encode(&text, Markers::Parse)), text);
    }
}

#[test]
fn stream_with_invalid_bytes() {
    let mut d = Decoder::default();
    assert_eq!(d.push(&[0xF0, 0x9F]), "");
    assert_eq!(d.push(&[0x98, 0x80, b'a']), "😀a");
    assert_eq!(d.push(&[0xFF, b'b', 0xC3]), "\u{FFFD}b");
    assert_eq!(d.push(b"c"), "\u{FFFD}c");
    assert_eq!(d.push(&[0xE4]), "");
    assert_eq!(d.finish(), "\u{FFFD}");
}
