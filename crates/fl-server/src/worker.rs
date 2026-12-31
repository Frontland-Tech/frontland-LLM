//! Runs requests on the model, one at a time, in the order they came.

use std::collections::VecDeque;
use std::sync::mpsc::Receiver;
use std::time::{Duration, Instant};

use fl_chat::{Piece, Reply, Style};
use fl_tokenizer::{Markers, Tokenizer};
use tokio::sync::mpsc::UnboundedSender;

use crate::Backend;
use crate::cache::{Cache, Conversation};
use crate::sampler::{Sampler, Sampling};

/// Tokens read before looking again whether the client is still there.
const STEP: usize = 512;

pub struct Job {
    pub prompt: Vec<u32>,
    /// Where other requests may part from this one.
    pub checkpoints: Vec<usize>,
    pub style: Style,
    pub reply: Reply,
    pub sampling: Sampling,
    pub max_tokens: usize,
    /// End the thinking after this many tokens.
    pub thinking_budget: Option<usize>,
    /// The call that the answer must start with.
    pub must_call: Option<MustCall>,
    pub one_call: bool,
    /// Closed when the client leaves, which stops the job.
    pub events: UnboundedSender<Event>,
}

#[derive(Clone, Debug, PartialEq)]
pub enum MustCall {
    Any,
    Named(String),
}

#[derive(Debug)]
pub enum Event {
    /// The job's turn has come. `cached` tokens of the prompt need no reading.
    Start {
        cached: usize,
    },
    Piece(Piece),
    Done(Done),
    Failed(String),
}

#[derive(Clone, Debug, PartialEq)]
pub struct Done {
    pub reason: Reason,
    /// Tokens written, thinking included.
    pub tokens: usize,
    pub thinking_tokens: usize,
}

#[derive(Clone, Debug, PartialEq)]
pub enum Reason {
    End,
    Call,
    StopString(String),
    Length,
}

/// Works until every sender of jobs is gone.
pub fn work<B: Backend>(backend: &B, tokenizer: &Tokenizer, cache_bytes: usize, jobs: Receiver<Job>) {
    let mut cache = Cache::new(cache_bytes);
    for job in jobs {
        if job.events.is_closed() {
            continue;
        }
        let mut conversation = cache.take(backend, &job.prompt);
        let events = job.events.clone();
        match run(backend, tokenizer, &mut conversation, job) {
            Ok(done) => {
                cache.put(conversation);
                if let Some(done) = done {
                    let _ = events.send(Event::Done(done));
                }
            }
            // After an error the state is of no use.
            Err(e) => {
                eprintln!("frontland: {e}");
                let _ = events.send(Event::Failed(e));
            }
        }
    }
}

/// Returns nothing when the client left.
fn run<B: Backend>(
    backend: &B,
    tokenizer: &Tokenizer,
    c: &mut Conversation<B>,
    job: Job,
) -> Result<Option<Done>, String> {
    let Job { prompt, mut checkpoints, mut reply, events, .. } = job;
    let cached = c.tokens.len();
    let _ = events.send(Event::Start { cached });

    if prompt.len() - cached > STEP {
        eprintln!("reading {} tokens, {cached} cached", prompt.len());
    }

    let start = Instant::now();
    // The last token is always read by itself, for the same prompt to be answered again at once.
    checkpoints.push(prompt.len() - 1);
    checkpoints.sort_unstable();
    let mut logits = Vec::new();
    while c.tokens.len() < prompt.len() {
        let at = c.tokens.len();
        if checkpoints.contains(&at) {
            c.checkpoint(backend);
        }
        let next = checkpoints.iter().copied().find(|&n| n > at).unwrap_or(prompt.len()).min(at + STEP);
        logits = backend.read(&mut c.state, &prompt[at..next])?;
        c.tokens.extend(&prompt[at..next]);
        if events.is_closed() {
            log(prompt.len(), cached, start.elapsed(), 0, Duration::ZERO, "client left");
            return Ok(None);
        }
    }
    let reading = start.elapsed();

    let start = Instant::now();
    let mut sampler = Sampler::new(job.sampling);
    let mut must_call = job.must_call;
    // Tokens to write whatever the model would.
    let mut forced = VecDeque::new();
    let mut pieces = Vec::new();
    let (mut tokens, mut thinking_tokens) = (0, 0);
    let reason = loop {
        if tokens == job.max_tokens {
            break Reason::Length;
        }
        if !reply.is_thinking()
            && let Some(call) = must_call.take()
        {
            let start = if tokens > 0 { job.style.call_after_thinking() } else { "<tool_call>\n" };
            forced.extend(tokenizer.encode(start, Markers::Parse));
            forced.extend(call.tokens(tokenizer));
        }
        if forced.is_empty() && reply.is_thinking() && job.thinking_budget.is_some_and(|b| thinking_tokens >= b) {
            forced.extend(tokenizer.encode(job.style.end_of_thinking(), Markers::Parse));
        }
        let token = forced.pop_front().unwrap_or_else(|| sampler.pick(&mut logits));
        if reply.is_end(token) {
            break Reason::End;
        }
        tokens += 1;
        thinking_tokens += usize::from(reply.is_thinking());
        reply.push(tokenizer, token, &mut pieces);
        let called = pieces.iter().any(|p| matches!(p, Piece::Call { .. }));
        pieces.drain(..).for_each(|p| drop(events.send(Event::Piece(p))));
        if events.is_closed() {
            log(prompt.len(), cached, reading, tokens, start.elapsed(), "client left");
            return Ok(None);
        }
        if let Some(s) = reply.stopped_by() {
            break Reason::StopString(s.into());
        }
        if called && job.one_call {
            break Reason::Call;
        }
        logits = backend.read(&mut c.state, &[token])?;
        c.tokens.push(token);
    };
    reply.finish(&mut pieces);
    pieces.drain(..).for_each(|p| drop(events.send(Event::Piece(p))));
    log(prompt.len(), cached, reading, tokens, start.elapsed(), "done");
    Ok(Some(Done { reason, tokens, thinking_tokens }))
}

impl MustCall {
    /// How the call goes on after its marker. It is cut where the model itself would cut it into tokens.
    fn tokens(&self, tokenizer: &Tokenizer) -> Vec<u32> {
        let start = match self {
            MustCall::Any => "<function".into(),
            MustCall::Named(name) => format!("<function={name}>\n"),
        };
        tokenizer.encode(&start, Markers::AsText)
    }
}

fn log(prompt: usize, cached: usize, reading: Duration, written: usize, writing: Duration, end: &str) {
    let rate = |tokens: usize, time: Duration| tokens as f64 / time.as_secs_f64().max(1e-9);
    eprintln!(
        "prompt {prompt} ({cached} cached, {:.1} tok/s), reply {written} ({:.1} tok/s), {end}",
        rate(prompt - cached, reading),
        rate(written, writing),
    );
}
