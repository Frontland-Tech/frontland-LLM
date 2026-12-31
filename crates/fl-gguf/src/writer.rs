use crate::{Array, DType, Value};

const ALIGNMENT: usize = 32;

/// Builds a GGUF v3 file in memory. Meant for tests and small derived files, not for whole models.
#[derive(Default)]
pub struct Writer {
    metadata: Vec<(String, Value)>,
    tensors: Vec<(String, Vec<u64>, DType, Vec<u8>)>,
}

impl Writer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn meta(mut self, key: impl Into<String>, value: Value) -> Self {
        self.metadata.push((key.into(), value));
        self
    }

    /// `data` must hold exactly the bytes `dims` and `dtype` call for.
    pub fn tensor(mut self, name: impl Into<String>, dims: &[u64], dtype: DType, data: Vec<u8>) -> Self {
        let n: u64 = dims.iter().product();
        assert_eq!(data.len() as u64, n / dtype.block_len() * dtype.block_bytes(), "tensor size");
        self.tensors.push((name.into(), dims.to_vec(), dtype, data));
        self
    }

    pub fn to_bytes(&self) -> Vec<u8> {
        let mut out = b"GGUF".to_vec();
        out.extend(3u32.to_le_bytes());
        out.extend((self.tensors.len() as u64).to_le_bytes());
        out.extend((self.metadata.len() as u64).to_le_bytes());
        for (key, value) in &self.metadata {
            put_str(&mut out, key);
            put_value(&mut out, value);
        }
        let mut offset = 0;
        for (name, dims, dtype, data) in &self.tensors {
            put_str(&mut out, name);
            out.extend((dims.len() as u32).to_le_bytes());
            dims.iter().for_each(|d| out.extend(d.to_le_bytes()));
            out.extend(dtype.id().to_le_bytes());
            out.extend((offset as u64).to_le_bytes());
            offset = (offset + data.len()).next_multiple_of(ALIGNMENT);
        }
        for (.., data) in &self.tensors {
            out.resize(out.len().next_multiple_of(ALIGNMENT), 0);
            out.extend(data);
        }
        out
    }
}

fn put_str(out: &mut Vec<u8>, s: &str) {
    out.extend((s.len() as u64).to_le_bytes());
    out.extend(s.as_bytes());
}

fn put_value(out: &mut Vec<u8>, value: &Value) {
    let mut kind = |k: u32| out.extend(k.to_le_bytes());
    match value {
        Value::Uint(v) => {
            kind(10);
            out.extend(v.to_le_bytes());
        }
        Value::Int(v) => {
            kind(11);
            out.extend(v.to_le_bytes());
        }
        Value::Float(v) => {
            kind(12);
            out.extend(v.to_le_bytes());
        }
        Value::Bool(v) => {
            kind(7);
            out.push(*v as u8);
        }
        Value::Str(v) => {
            kind(8);
            put_str(out, v);
        }
        Value::Array(a) => {
            kind(9);
            kind(match a {
                Array::Uint(_) => 10,
                Array::Int(_) => 11,
                Array::Float(_) => 12,
                Array::Bool(_) => 7,
                Array::Str(_) => 8,
            });
            out.extend((a.len() as u64).to_le_bytes());
            match a {
                Array::Uint(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
                Array::Int(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
                Array::Float(v) => v.iter().for_each(|x| out.extend(x.to_le_bytes())),
                Array::Bool(v) => out.extend(v.iter().map(|&b| b as u8)),
                Array::Str(v) => v.iter().for_each(|s| put_str(out, s)),
            }
        }
    }
}
