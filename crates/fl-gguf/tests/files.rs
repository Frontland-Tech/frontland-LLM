use std::path::PathBuf;

use fl_gguf::{Array, DType, Gguf, Model, Value, Writer};

/// A directory of its own for each test, removed at the end.
struct Dir(PathBuf);

impl Dir {
    fn new(name: &str) -> Self {
        let dir = std::env::temp_dir().join(format!("fl-gguf-{}-{name}", std::process::id()));
        std::fs::create_dir_all(&dir).unwrap();
        Self(dir)
    }

    fn write(&self, name: &str, bytes: &[u8]) -> PathBuf {
        let path = self.0.join(name);
        std::fs::write(&path, bytes).unwrap();
        path
    }
}

impl Drop for Dir {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.0);
    }
}

fn sample() -> Writer {
    Writer::new()
        .meta("general.architecture", Value::Str("qwen4exp".into()))
        .meta("n", Value::Uint(7))
        .meta("neg", Value::Int(-3))
        .meta("words", Value::Array(Array::Str(vec!["olá".into(), "".into()])))
        .meta("flags", Value::Array(Array::Bool(vec![true, false])))
        .tensor("a", &[4, 2], DType::F32, (0..32).collect())
        .tensor("q", &[64, 3], DType::Q2_0, vec![9; 54])
        .tensor("b", &[3], DType::I8, vec![1, 2, 3])
}

fn error(bytes: &[u8], name: &str) -> String {
    let dir = Dir::new(name);
    Gguf::open(dir.write("x.gguf", bytes)).err().expect("must be refused").to_string()
}

#[test]
fn round_trip() {
    let dir = Dir::new("round-trip");
    let g = Gguf::open(dir.write("x.gguf", &sample().to_bytes())).unwrap();
    assert_eq!(g.get("general.architecture").unwrap().as_str(), Some("qwen4exp"));
    assert_eq!(g.get("n").unwrap().as_u64(), Some(7));
    assert_eq!(g.get("neg").unwrap().as_u64(), None);
    assert_eq!(g.get("words").unwrap().as_array().unwrap().as_strs().unwrap(), ["olá", ""]);
    assert_eq!(g.get("flags").unwrap().as_array().unwrap().to_u64s().unwrap(), [1, 0]);
    assert_eq!(g.data("a").unwrap(), (0..32).collect::<Vec<u8>>());
    assert_eq!(g.data("q").unwrap(), [9; 54]);
    assert_eq!(g.data("b").unwrap(), [1, 2, 3]);
    assert!(g.data("missing").is_none());
}

/// Cutting the file anywhere must give an error, never a panic or a partial model.
#[test]
fn every_truncation_is_refused() {
    let dir = Dir::new("truncation");
    let bytes = sample().to_bytes();
    for n in 1..bytes.len() {
        assert!(Gguf::open(dir.write("x.gguf", &bytes[..n])).is_err(), "{n} of {} bytes were accepted", bytes.len());
    }
}

/// Flipping any header byte may give an error or a different model, but must not panic.
#[test]
fn corruption_does_not_panic() {
    let dir = Dir::new("corruption");
    let bytes = sample().to_bytes();
    for i in 0..bytes.len() {
        for flip in [0x01, 0x80, 0xff] {
            let mut bad = bytes.clone();
            bad[i] ^= flip;
            if let Ok(g) = Gguf::open(dir.write("x.gguf", &bad)) {
                g.tensors().iter().for_each(|t| assert!(g.data(&t.name).is_some()));
            }
        }
    }
}

#[test]
fn clear_messages() {
    assert!(error(b"PK\x03\x04 not a model", "magic").contains("not a GGUF file"));
    let twice = sample().tensor("a", &[1], DType::I8, vec![0]).to_bytes();
    assert!(error(&twice, "twice").contains("tensor a appears twice"));
    let mut cut = sample().to_bytes();
    cut.pop();
    assert!(error(&cut, "cut").contains("incomplete"));
}

#[test]
fn split_models() {
    let dir = Dir::new("split");
    let first = Writer::new().meta("split.tensors.count", Value::Uint(2)).tensor("a", &[1], DType::I8, vec![1]);
    let second = Writer::new().tensor("b", &[1], DType::I8, vec![2]);
    dir.write("m-00001-of-00002.gguf", &first.to_bytes());
    let path = dir.write("m-00002-of-00002.gguf", &second.to_bytes());
    let m = Model::open(&path).unwrap();
    assert_eq!(m.files().len(), 2);
    assert_eq!((m.tensor("a").unwrap().data, m.tensor("b").unwrap().data), (&[1u8][..], &[2u8][..]));

    dir.write("m-00002-of-00002.gguf", &Writer::new().to_bytes());
    assert!(Model::open(&path).err().unwrap().to_string().contains("not the 2 announced"));
    dir.write("m-00002-of-00002.gguf", &first.to_bytes());
    assert!(Model::open(&path).err().unwrap().to_string().contains("more than one file"));
    std::fs::remove_file(&path).unwrap();
    assert!(Model::open(&path).is_err());
}
