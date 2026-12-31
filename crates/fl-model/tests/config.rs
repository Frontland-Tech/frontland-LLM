use std::collections::HashMap;

use fl_gguf::{Array, Gguf, Value};
use fl_model::{Config, LayerKind};

/// Metadata of the published Qwen3.8-Flash-Next IQ3_S file (its first 2,710 bytes; see
/// THIRD_PARTY_NOTICES.md). The bytes stop inside the vocabulary, the last key, so the counts in
/// the header are rewritten to what is there.
fn flash_next() -> HashMap<String, Value> {
    let mut bytes = include_bytes!("data/flash-next-iq3_s-header.bin").to_vec();
    let key = b"tokenizer.ggml.tokens";
    let at = bytes.windows(key.len()).position(|w| w == key).unwrap() - 8;
    bytes.truncate(at);
    bytes[8..16].copy_from_slice(&0u64.to_le_bytes());
    let path =
        std::env::temp_dir().join(format!("fl-model-{}-{:?}.gguf", std::process::id(), std::thread::current().id()));
    let count = (1..100u64).find_map(|n| {
        bytes[16..24].copy_from_slice(&n.to_le_bytes());
        std::fs::write(&path, &bytes).unwrap();
        Gguf::open(&path).ok().filter(|g| g.get("tokenizer.ggml.pre").is_some())
    });
    let _ = std::fs::remove_file(&path);
    count.expect("the fixture parses").metadata().iter().cloned().collect()
}

fn read(m: &HashMap<String, Value>) -> Result<Config, String> {
    Config::read(|k| m.get(k)).map_err(|e| e.to_string())
}

#[test]
fn real_flash_next_header() {
    let c = read(&flash_next()).unwrap();
    assert_eq!(c.name, "Qwen3.8-Flash-Next GSQ-RCO");
    assert_eq!((c.embedding, c.layers.len(), c.attention_layers(), c.mtp_layers), (2560, 48, 12, 0));
    assert_eq!(c.layers[..4], [LayerKind::DeltaNet, LayerKind::DeltaNet, LayerKind::DeltaNet, LayerKind::Attention]);
    assert_eq!((c.attention.heads, c.attention.kv_heads, c.attention.head_dim), (24, 2, 256));
    assert_eq!((c.indexer.heads, c.indexer.key_dim, c.indexer.top_k, c.indexer.block), (4, 128, 2048, 4));
    assert_eq!((c.delta_net.key_heads, c.delta_net.value_heads, c.delta_net.value_dim()), (16, 48, 6144));
    assert_eq!((c.hyper.streams, c.hyper.low_rank), (4, 320));
    assert_eq!((c.experts.count, c.experts.used, c.experts.hidden, c.experts.shared_hidden), (512, 10, 640, 640));
    assert_eq!((c.ngram.head_dim, c.ngram.head_offsets.len()), (160, 16));
}

/// Qwen4-35B-A3B's shape: 40 layers and an MTP block inside the file, counted in block_count.
#[test]
fn mtp_block_is_not_a_main_layer() {
    let mut m = flash_next();
    m.insert("qwen4exp.block_count".into(), Value::Uint(41));
    m.insert("qwen4exp.nextn_predict_layers".into(), Value::Uint(1));
    let c = read(&m).unwrap();
    assert_eq!((c.layers.len(), c.attention_layers(), c.mtp_layers), (40, 10, 1));
}

#[test]
fn bad_metadata_is_named() {
    for (key, value, expected) in [
        ("general.architecture", Value::Str("llama".into()), "llama is not supported"),
        ("qwen4exp.expert_used_count", Value::Uint(513), "expert_used_count"),
        ("qwen4exp.block_count", Value::Uint(49), "compress_ratios has 48 entries"),
        ("qwen4exp.embedding_length", Value::Str("x".into()), "embedding_length has an unexpected value"),
        ("qwen4exp.full_attention_interval", Value::Uint(3), "disagrees"),
        ("qwen4exp.attention.recurrent_layers", Value::Array(Array::Bool(vec![true; 48])), "disagrees"),
        ("qwen4exp.ssm.inner_size", Value::Uint(1), "inner_size"),
        ("qwen4exp.ple.layers", Value::Array(Array::Uint(vec![48])), "names layer 48"),
    ] {
        let mut m = flash_next();
        m.insert(key.into(), value);
        let e = read(&m).unwrap_err();
        assert!(e.contains(expected), "{key}: {e}");
    }
    let mut m = flash_next();
    m.remove("qwen4exp.expert_count");
    assert!(read(&m).unwrap_err().contains("expert_count is missing"));
}
