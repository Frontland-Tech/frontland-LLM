//! Finds a model's tensors and checks their sizes, so that the computation can rely on them.

use fl_gguf::{Error, Model, Result};
use fl_model::{Config, LayerKind};
use fl_tensor::{Matrix, can_decode};

use crate::attention::AttentionWeights;
use crate::delta_net::DeltaNetWeights;
use crate::experts::{ExpertWeights, FeedForward};
use crate::ngram::NgramWeights;
use crate::residual::Mix;

pub struct Weights<'m> {
    pub(crate) token_embedding: Matrix<'m>,
    pub(crate) ngram_table: Matrix<'m>,
    pub(crate) layers: Vec<Layer<'m>>,
    pub(crate) output_mix: Mix<'m>,
    pub(crate) output: Matrix<'m>,
}

pub(crate) struct Layer<'m> {
    pub ngram: Option<NgramWeights<'m>>,
    pub mixer_mix: Mix<'m>,
    pub mixer: Mixer<'m>,
    pub experts_mix: Mix<'m>,
    pub experts: ExpertWeights<'m>,
}

pub(crate) enum Mixer<'m> {
    DeltaNet(DeltaNetWeights<'m>),
    Attention(AttentionWeights<'m>),
}

impl<'m> Weights<'m> {
    pub fn read(model: &'m Model, c: &Config) -> Result<Self> {
        let find = Finder { model, c, prefix: String::new() };
        let vocab = find.shape("token_embd.weight")?.last().copied().unwrap_or(0) as usize;
        let n = &c.ngram;
        let table = n.head_offsets.iter().zip(&n.head_vocab_sizes).map(|(o, s)| o + s).max().unwrap_or(0);
        let table_rows = find.shape("per_layer_token_embd.weight")?.last().copied().unwrap_or(0);
        if table_rows < table {
            return Err(Error::new(format!("per_layer_token_embd.weight has {table_rows} rows, {table} are used")));
        }
        Ok(Self {
            token_embedding: find.matrix("token_embd.weight", vocab, c.embedding)?,
            ngram_table: find.matrix("per_layer_token_embd.weight", table_rows as usize, n.head_dim)?,
            layers: (0..c.layers.len())
                .map(|i| Finder { model, c, prefix: format!("blk.{i}.") }.layer(i))
                .collect::<Result<_>>()?,
            output_mix: find.mix("output_hc", false)?,
            output: find.matrix("output.weight", vocab, c.embedding)?,
        })
    }
}

struct Finder<'m, 'c> {
    model: &'m Model,
    c: &'c Config,
    prefix: String,
}

impl<'m> Finder<'m, '_> {
    fn shape(&self, name: &str) -> Result<&'m [u64]> {
        let name = format!("{}{name}", self.prefix);
        Ok(&self.model.tensor(&name).ok_or_else(|| Error::new(format!("tensor {name} is missing")))?.info.dims)
    }

    fn matrix(&self, name: &str, rows: usize, cols: usize) -> Result<Matrix<'m>> {
        let shape = self.shape(name)?;
        let name = format!("{}{name}", self.prefix);
        let t = self.model.tensor(&name).expect("shape found it");
        if !can_decode(t.info.dtype) {
            return Err(Error::new(format!("tensor {name} is {}, which is not supported yet", t.info.dtype)));
        }
        let ok = shape.first() == Some(&(cols as u64)) && shape.iter().product::<u64>() == (rows * cols) as u64;
        ok.then(|| Matrix::new(t.data, t.info.dtype, rows, cols))
            .flatten()
            .ok_or_else(|| Error::new(format!("tensor {name} has shape {shape:?}, not {rows} rows of {cols}")))
    }

    /// Two matrices that read the same input. Files may join them, `a`'s rows first.
    fn pair(
        &self,
        joined: &str,
        (a, a_rows): (&str, usize),
        (b, b_rows): (&str, usize),
        cols: usize,
    ) -> Result<(Matrix<'m>, Matrix<'m>)> {
        if self.shape(joined).is_ok() {
            let m = self.matrix(joined, a_rows + b_rows, cols)?;
            return Ok((m.slice(0..a_rows), m.slice(a_rows..a_rows + b_rows)));
        }
        Ok((self.matrix(a, a_rows, cols)?, self.matrix(b, b_rows, cols)?))
    }

    fn vector(&self, name: &str, len: usize) -> Result<Vec<f32>> {
        Ok(self.matrix(name, 1, len)?.to_vec())
    }

    /// One short convolution per channel.
    fn conv(&self, name: &str, channels: usize, kernel: usize) -> Result<Vec<f32>> {
        Ok(self.matrix(name, channels, kernel)?.to_vec())
    }

    fn mix(&self, name: &str, adds_back: bool) -> Result<Mix<'m>> {
        let (embedding, streams, low) = (self.c.embedding, self.c.hyper.streams, self.c.hyper.low_rank);
        let width = embedding * streams;
        let down = format!("{name}_down.weight");
        let (down, inject) = if adds_back {
            let (inject, joined) = (format!("{name}_inject.weight"), format!("{name}_down_inject.weight"));
            let (down, inject) = self.pair(&joined, (&down, low), (&inject, streams), width)?;
            (down, Some(inject))
        } else {
            (self.matrix(&down, low, width)?, None)
        };
        Ok(Mix {
            norm: self.vector(&format!("{name}_norm.weight"), width)?,
            down,
            up: self.matrix(&format!("{name}_up.weight"), width, low)?,
            inject,
            embedding,
            eps: self.c.norm_eps as f32,
        })
    }

    fn layer(&self, i: usize) -> Result<Layer<'m>> {
        Ok(Layer {
            ngram: self.c.ngram.layers.contains(&i).then(|| self.ngram()).transpose()?,
            mixer_mix: self.mix("hc_attn", true)?,
            mixer: match self.c.layers[i] {
                LayerKind::DeltaNet => Mixer::DeltaNet(self.delta_net()?),
                LayerKind::Attention => Mixer::Attention(self.attention()?),
            },
            experts_mix: self.mix("hc_ffn", true)?,
            experts: self.experts()?,
        })
    }

    fn delta_net(&self) -> Result<DeltaNetWeights<'m>> {
        let (d, embedding) = (&self.c.delta_net, self.c.embedding);
        let channels = d.state * (2 * d.key_heads + d.value_heads);
        let (qkv, gate) = self.pair(
            "attn_qkv_gate.weight",
            ("attn_qkv.weight", channels),
            ("attn_gate.weight", d.value_dim()),
            embedding,
        )?;
        let (beta, alpha) = self.pair(
            "ssm_beta_alpha.weight",
            ("ssm_beta.weight", d.value_heads),
            ("ssm_alpha.weight", d.value_heads),
            embedding,
        )?;
        Ok(DeltaNetWeights {
            qkv,
            gate,
            beta,
            alpha,
            out: self.matrix("ssm_out.weight", embedding, d.value_dim())?,
            conv: self.conv("ssm_conv1d.weight", channels, d.conv_kernel)?,
            rate: self.vector("ssm_a", d.value_heads)?,
            alpha_bias: self.vector("ssm_dt.bias", d.value_heads)?,
            norm: self.vector("ssm_norm.weight", d.state)?,
        })
    }

    fn attention(&self) -> Result<AttentionWeights<'m>> {
        let (a, i, embedding) = (&self.c.attention, &self.c.indexer, self.c.embedding);
        let (heads, kv_heads) = (a.heads * a.head_dim, a.kv_heads * a.head_dim);
        Ok(AttentionWeights {
            query_gate: self.matrix("attn_q.weight", 2 * heads, embedding)?,
            key: self.matrix("attn_k.weight", kv_heads, embedding)?,
            value: self.matrix("attn_v.weight", kv_heads, embedding)?,
            out: self.matrix("attn_output.weight", embedding, heads)?,
            query_norm: self.vector("attn_q_norm.weight", a.head_dim)?,
            key_norm: self.vector("attn_k_norm.weight", a.head_dim)?,
            index_query: self.matrix("indexer.q_proj.weight", i.heads * i.key_dim, embedding)?,
            index_key: self.matrix("indexer.k_proj.weight", i.key_dim, embedding)?,
            index_query_norm: self.vector("indexer.q_norm.weight", i.key_dim)?,
            index_key_norm: self.vector("indexer.k_norm.weight", i.key_dim)?,
        })
    }

    fn experts(&self) -> Result<ExpertWeights<'m>> {
        let (e, embedding) = (&self.c.experts, self.c.embedding);
        let feed_forward = |suffix: &str, n: usize, hidden: usize| {
            Ok::<_, Error>(FeedForward {
                gate: self.matrix(&format!("ffn_gate_{suffix}.weight"), n * hidden, embedding)?,
                up: self.matrix(&format!("ffn_up_{suffix}.weight"), n * hidden, embedding)?,
                down: self.matrix(&format!("ffn_down_{suffix}.weight"), n * embedding, hidden)?,
            })
        };
        Ok(ExpertWeights {
            router: self.matrix("ffn_gate_inp.weight", e.count, embedding)?,
            experts: feed_forward("exps", e.count, e.hidden)?,
            shared: feed_forward("shexp", 1, e.shared_hidden)?,
            shared_gate: self.matrix("ffn_gate_inp_shexp.weight", 1, embedding)?,
        })
    }

    fn ngram(&self) -> Result<NgramWeights<'m>> {
        let (n, embedding) = (&self.c.ngram, self.c.embedding);
        let (width, input) = (embedding * self.c.hyper.streams, n.head_offsets.len() * n.head_dim);
        Ok(NgramWeights {
            key: self.matrix("ple_key.weight", width, input)?,
            value: self.matrix("ple_value.weight", embedding, input)?,
            key_norm: self.vector("ple_norm_key.weight", width)?,
            query_norm: self.vector("ple_norm_query.weight", width)?,
            conv_norm: self.vector("ple_norm_conv.weight", width)?,
            conv: self.conv("ple_conv1d.weight", width, n.conv_kernel)?,
        })
    }
}
