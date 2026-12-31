//! What a model is: its architecture's dimensions, read from metadata and checked.

use fl_gguf::{Array, Error, Result, Value};

/// The one architecture supported so far: Qwen4-35B-A3B and Qwen3.8-Flash-Next share it.
pub const QWEN4: &str = "qwen4exp";

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum LayerKind {
    /// Gated DeltaNet: a recurrent state, no key/value cache.
    DeltaNet,
    /// Full attention over cells picked by the indexer.
    Attention,
}

/// Dimensions of a `qwen4exp` model.
#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub name: String,
    pub embedding: usize,
    pub context: usize,
    pub norm_eps: f64,
    /// The main layers; the drafting (MTP) blocks after them are not listed.
    pub layers: Vec<LayerKind>,
    pub mtp_layers: usize,
    pub attention: Attention,
    pub indexer: Indexer,
    pub delta_net: DeltaNet,
    pub hyper: HyperConnections,
    pub experts: Experts,
    pub ngram: Ngram,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Attention {
    pub heads: usize,
    pub kv_heads: usize,
    pub head_dim: usize,
    pub rope_dims: usize,
    pub rope_sections: Vec<usize>,
    pub rope_base: f64,
}

/// Chooses which cells each attention layer reads.
#[derive(Clone, Debug, PartialEq)]
pub struct Indexer {
    pub heads: usize,
    pub key_dim: usize,
    pub top_k: usize,
    /// Cells pooled into one indexer key.
    pub block: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct DeltaNet {
    pub state: usize,
    pub key_heads: usize,
    pub value_heads: usize,
    pub conv_kernel: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct HyperConnections {
    pub streams: usize,
    pub low_rank: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Experts {
    pub count: usize,
    pub used: usize,
    pub hidden: usize,
    pub shared_hidden: usize,
}

/// The per-layer n-gram embedding table (PLE).
#[derive(Clone, Debug, PartialEq)]
pub struct Ngram {
    pub layers: Vec<usize>,
    pub size: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub conv_kernel: usize,
    pub eos_token: u32,
    pub multipliers: Vec<u64>,
    pub head_offsets: Vec<u64>,
    pub head_vocab_sizes: Vec<u64>,
}

impl Config {
    /// Reads the configuration through a metadata lookup such as `Model::get`.
    pub fn read<'a>(get: impl Fn(&str) -> Option<&'a Value>) -> Result<Self> {
        let arch = get("general.architecture").and_then(Value::as_str).unwrap_or("(none)");
        if arch != QWEN4 {
            return Err(Error::new(format!("architecture {arch} is not supported ({QWEN4} is)")));
        }
        let k = Keys { get: &get };

        let blocks = k.size("block_count")?;
        let mtp_layers = k.size_or("nextn_predict_layers", 0)?;
        let n_layers = blocks
            .checked_sub(mtp_layers)
            .filter(|&n| n > 0)
            .ok_or_else(|| k.bad("block_count", "leaves no main layers"))?;
        let (layers, block) = k.layers(n_layers)?;

        let config = Self {
            name: get("general.name").and_then(Value::as_str).unwrap_or(QWEN4).to_string(),
            embedding: k.size("embedding_length")?,
            context: k.size("context_length")?,
            norm_eps: k.float("attention.layer_norm_rms_epsilon")?,
            layers,
            mtp_layers,
            attention: Attention {
                heads: k.size("attention.head_count")?,
                kv_heads: k.size("attention.head_count_kv")?,
                head_dim: k.size("attention.key_length")?,
                rope_dims: k.size("rope.dimension_count")?,
                rope_sections: k.sizes("rope.dimension_sections")?,
                rope_base: k.float("rope.freq_base")?,
            },
            indexer: Indexer {
                heads: k.size("attention.indexer.head_count")?,
                key_dim: k.size("attention.indexer.key_length")?,
                top_k: k.size("attention.indexer.top_k")?,
                block,
            },
            delta_net: DeltaNet {
                state: k.size("ssm.state_size")?,
                key_heads: k.size("ssm.group_count")?,
                value_heads: k.size("ssm.time_step_rank")?,
                conv_kernel: k.size("ssm.conv_kernel")?,
            },
            hyper: HyperConnections {
                streams: k.size("hyper_connection.count")?,
                low_rank: k.size("hyper_connection.low_rank")?,
            },
            experts: Experts {
                count: k.size("expert_count")?,
                used: k.size("expert_used_count")?,
                hidden: k.size("expert_feed_forward_length")?,
                shared_hidden: k.size("expert_shared_feed_forward_length")?,
            },
            ngram: Ngram {
                layers: k.sizes("ple.layers")?,
                size: k.size("ple.ngram_size")?,
                heads: k.size("ple.heads_per_ngram")?,
                head_dim: k.size("embedding_length_per_layer_input")?,
                conv_kernel: k.size("ple.conv_kernel")?,
                eos_token: k.uint("ple.eos_token_id")? as u32,
                multipliers: k.uints("ple.layer_multipliers")?,
                head_offsets: k.uints("ple.head_offsets")?,
                head_vocab_sizes: k.uints("ple.head_vocab_sizes")?,
            },
        };
        config.check(&k)?;
        Ok(config)
    }

    fn check(&self, k: &Keys<'_, '_>) -> Result<()> {
        let e = &self.experts;
        if e.used == 0 || e.used > e.count {
            return Err(k.bad("expert_used_count", &format!("is {} of {} experts", e.used, e.count)));
        }
        if !self.attention.heads.is_multiple_of(self.attention.kv_heads.max(1)) {
            return Err(k.bad("attention.head_count_kv", "does not divide head_count"));
        }
        if k.size_or("ssm.inner_size", self.delta_net.value_dim())? != self.delta_net.value_dim() {
            return Err(k.bad("ssm.inner_size", "is not state_size x time_step_rank"));
        }
        let (a, i, d) = (&self.attention, &self.indexer, &self.delta_net);
        if a.kv_heads == 0 || self.hyper.streams == 0 || d.key_heads == 0 || d.conv_kernel == 0 {
            return Err(Error::new(format!("{QWEN4}: a head, stream or convolution count is zero")));
        }
        if a.rope_dims > a.head_dim.min(i.key_dim) || !a.rope_dims.is_multiple_of(2) {
            return Err(k.bad("rope.dimension_count", &format!("is {}, which does not fit the heads", a.rope_dims)));
        }
        if d.state > 256 {
            return Err(k.bad("ssm.state_size", &format!("is {}, more than 256", d.state)));
        }
        let n = &self.ngram;
        if n.size == 0 || n.conv_kernel == 0 || n.head_vocab_sizes.contains(&0) {
            return Err(Error::new(format!("{QWEN4}: an n-gram size is zero")));
        }
        if n.head_offsets.len() != (n.size - 1) * n.heads || n.head_vocab_sizes.len() != n.head_offsets.len() {
            return Err(k.bad("ple.head_offsets", "or ple.head_vocab_sizes has the wrong length"));
        }
        if n.multipliers.len() != n.size {
            return Err(k.bad("ple.layer_multipliers", "has the wrong length"));
        }
        if let Some(l) = n.layers.iter().find(|&&l| l >= self.layers.len()) {
            return Err(k.bad("ple.layers", &format!("names layer {l} of {}", self.layers.len())));
        }
        Ok(())
    }

    pub fn attention_layers(&self) -> usize {
        self.layers.iter().filter(|&&l| l == LayerKind::Attention).count()
    }
}

impl DeltaNet {
    pub fn value_dim(&self) -> usize {
        self.state * self.value_heads
    }
}

/// Typed access to the `qwen4exp.*` keys, with errors that name the key.
struct Keys<'g, 'a> {
    get: &'g dyn Fn(&str) -> Option<&'a Value>,
}

impl<'a> Keys<'_, 'a> {
    fn bad(&self, key: &str, why: &str) -> Error {
        Error::new(format!("{QWEN4}.{key} {why}"))
    }

    fn find<T>(&self, key: &str, read: impl Fn(&'a Value) -> Option<T>) -> Result<Option<T>> {
        (self.get)(&format!("{QWEN4}.{key}"))
            .map(|v| read(v).ok_or_else(|| self.bad(key, &format!("has an unexpected value: {v}"))))
            .transpose()
    }

    fn need<T>(&self, key: &str, read: impl Fn(&'a Value) -> Option<T>) -> Result<T> {
        self.find(key, read)?.ok_or_else(|| self.bad(key, "is missing"))
    }

    fn uint(&self, key: &str) -> Result<u64> {
        self.need(key, Value::as_u64)
    }

    fn size(&self, key: &str) -> Result<usize> {
        self.need(key, to_size)
    }

    fn size_or(&self, key: &str, default: usize) -> Result<usize> {
        Ok(self.find(key, to_size)?.unwrap_or(default))
    }

    fn float(&self, key: &str) -> Result<f64> {
        self.need(key, Value::as_f64)
    }

    fn uints(&self, key: &str) -> Result<Vec<u64>> {
        self.need(key, |v| v.as_array().and_then(Array::to_u64s))
    }

    fn sizes(&self, key: &str) -> Result<Vec<usize>> {
        Ok(self.uints(key)?.into_iter().map(|v| v as usize).collect())
    }

    /// The layer pattern and the indexer's block. `compress_ratios` gives both: 0 for DeltaNet,
    /// the block size for attention. `recurrent_layers` and `full_attention_interval` repeat the
    /// pattern in some files, and must then agree with it.
    fn layers(&self, n: usize) -> Result<(Vec<LayerKind>, usize)> {
        const RATIOS: &str = "attention.compress_ratios";
        let mut ratios = self.sizes(RATIOS)?;
        if ratios.len() < n {
            return Err(self.bad(RATIOS, &format!("has {} entries for {n} layers", ratios.len())));
        }
        ratios.truncate(n);
        let mut blocks = ratios.iter().copied().filter(|&r| r != 0);
        let block = blocks.next().ok_or_else(|| self.bad(RATIOS, "names no attention layer"))?;
        if blocks.any(|b| b != block) {
            return Err(self.bad(RATIOS, "mixes block sizes"));
        }
        let layers: Vec<_> =
            ratios.iter().map(|&r| if r == 0 { LayerKind::DeltaNet } else { LayerKind::Attention }).collect();

        let recurrent = self.find("attention.recurrent_layers", |v| v.as_array().and_then(Array::to_u64s))?;
        if recurrent.is_some_and(|r| {
            r.len() < n || r.iter().zip(&layers).any(|(&r, &l)| (r != 0) != (l == LayerKind::DeltaNet))
        }) {
            return Err(self.bad("attention.recurrent_layers", "disagrees with attention.compress_ratios"));
        }
        let interval = self.find("full_attention_interval", to_size)?;
        if interval.is_some_and(|every| {
            every == 0 || layers.iter().enumerate().any(|(i, &l)| ((i + 1) % every == 0) != (l == LayerKind::Attention))
        }) {
            return Err(self.bad("full_attention_interval", "disagrees with attention.compress_ratios"));
        }
        Ok((layers, block))
    }
}

fn to_size(v: &Value) -> Option<usize> {
    v.as_u64().and_then(|v| usize::try_from(v).ok())
}
