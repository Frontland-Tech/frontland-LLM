//! Runs a model on the processor, simply and exactly: the reference that faster backends are checked against.

mod attention;
mod delta_net;
mod experts;
mod math;
mod ngram;
mod residual;
mod weights;

use fl_gguf::{Error, Model, Result};
use fl_model::Config;

use attention::AttentionState;
use delta_net::DeltaNetState;
use ngram::NgramState;
pub use weights::Weights;
use weights::{Layer, Mixer};

/// Tokens computed together. It changes the speed, never the result.
const BATCH: usize = 256;

pub struct Engine<'m> {
    config: Config,
    weights: Weights<'m>,
}

/// What the model remembers of the tokens it has read. A clone continues independently.
#[derive(Clone)]
pub struct State {
    tokens: usize,
    layers: Vec<LayerState>,
}

#[derive(Clone)]
struct LayerState {
    mixer: MixerState,
    ngram: Option<NgramState>,
}

#[derive(Clone)]
enum MixerState {
    DeltaNet(DeltaNetState),
    Attention(AttentionState),
}

/// The tokens to give logits for.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Logits {
    Last,
    All,
}

impl State {
    /// How many tokens have been read.
    pub fn len(&self) -> usize {
        self.tokens
    }

    pub fn is_empty(&self) -> bool {
        self.tokens == 0
    }
}

impl<'m> Engine<'m> {
    pub fn new(model: &'m Model) -> Result<Self> {
        let config = Config::read(|k| model.get(k))?;
        let weights = Weights::read(model, &config)?;
        Ok(Self { config, weights })
    }

    pub fn config(&self) -> &Config {
        &self.config
    }

    pub fn vocab_len(&self) -> usize {
        self.weights.output.rows()
    }

    pub fn start(&self) -> State {
        let layers = self.weights.layers.iter().map(|layer| LayerState {
            mixer: match layer.mixer {
                Mixer::DeltaNet(_) => MixerState::DeltaNet(DeltaNetState::new(&self.config.delta_net)),
                Mixer::Attention(_) => MixerState::Attention(AttentionState::new(&self.config.indexer)),
            },
            ngram: layer.ngram.as_ref().map(|_| NgramState::new(&self.config)),
        });
        State { tokens: 0, layers: layers.collect() }
    }

    /// Reads `tokens` after those `state` has read. Returns the logits of the asked tokens, one after another.
    pub fn forward(&self, state: &mut State, tokens: &[u32], logits: Logits) -> Result<Vec<f32>> {
        let vocab = self.vocab_len();
        if let Some(t) = tokens.iter().find(|&&t| t as usize >= vocab) {
            return Err(Error::new(format!("token {t} is outside the vocabulary of {vocab}")));
        }
        if state.tokens + tokens.len() > self.config.context {
            let (n, max) = (state.tokens + tokens.len(), self.config.context);
            return Err(Error::new(format!("{n} tokens do not fit the model's context of {max}")));
        }
        let mut out = Vec::new();
        let last = tokens.len().div_ceil(BATCH);
        for (i, batch) in tokens.chunks(BATCH).enumerate() {
            let hidden = self.batch(state, batch);
            let wanted = match logits {
                Logits::All => &hidden[..],
                Logits::Last if i + 1 == last => &hidden[hidden.len() - self.width()..],
                Logits::Last => continue,
            };
            out.extend(self.weights.output.mul(&self.weights.output_mix.mix(wanted).0));
        }
        Ok(out)
    }

    /// Values in all residual streams of one token.
    fn width(&self) -> usize {
        self.config.embedding * self.config.hyper.streams
    }

    /// Runs the layers and returns the residual streams of each token.
    fn batch(&self, state: &mut State, tokens: &[u32]) -> Vec<f32> {
        let c = &self.config;
        let mut hidden = vec![0.0; tokens.len() * self.width()];
        for (&t, streams) in tokens.iter().zip(hidden.chunks_exact_mut(self.width())) {
            let (first, others) = streams.split_at_mut(c.embedding);
            self.weights.token_embedding.row(t as usize, first);
            others.chunks_exact_mut(c.embedding).for_each(|s| s.copy_from_slice(first));
        }
        for (layer, state_of) in self.weights.layers.iter().zip(&mut state.layers) {
            self.layer(layer, state_of, state.tokens, tokens, &mut hidden);
        }
        state.tokens += tokens.len();
        hidden
    }

    fn layer(&self, w: &Layer, state: &mut LayerState, first: usize, tokens: &[u32], hidden: &mut [f32]) {
        let c = &self.config;
        if let (Some(w), Some(state)) = (&w.ngram, &mut state.ngram) {
            let added = ngram::forward(w, &self.weights.ngram_table, c, state, tokens, hidden);
            hidden.iter_mut().zip(added).for_each(|(h, a)| *h += a);
        }
        let (x, inject) = w.mixer_mix.mix(hidden);
        let y = match (&w.mixer, &mut state.mixer) {
            (Mixer::DeltaNet(w), MixerState::DeltaNet(s)) => delta_net::forward(w, &c.delta_net, c.norm_eps, s, &x),
            (Mixer::Attention(w), MixerState::Attention(s)) => attention::forward(w, c, s, first, &x),
            _ => unreachable!("the state was made for this model"),
        };
        residual::add(hidden, &y, &inject, c.embedding);
        let (x, inject) = w.experts_mix.mix(hidden);
        residual::add(hidden, &experts::forward(&w.experts, &c.experts, &x), &inject, c.embedding);
    }
}
