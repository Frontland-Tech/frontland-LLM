//! Keeps the states of past conversations, so that a request reads only what is new in its prompt.

use crate::Backend;

/// Checkpoints kept for each conversation.
const CHECKPOINTS: usize = 6;

pub struct Cache<B: Backend> {
    /// The most recently used is last.
    conversations: Vec<Conversation<B>>,
    /// Memory for conversations that no request is using.
    budget: usize,
}

pub struct Conversation<B: Backend> {
    pub tokens: Vec<u32>,
    pub state: B::State,
    /// In order of length.
    checkpoints: Vec<(usize, B::Checkpoint)>,
}

impl<B: Backend> Cache<B> {
    pub fn new(budget: usize) -> Self {
        Self { conversations: Vec::new(), budget }
    }

    /// The conversation that has read the most of `prompt`, and nothing else. At least one token is left to read.
    pub fn take(&mut self, backend: &B, prompt: &[u32]) -> Conversation<B> {
        let best = self.conversations.iter().enumerate().map(|(i, c)| (c.usable(prompt), i)).max();
        let Some((usable, i)) = best.filter(|(usable, _)| *usable > 0) else {
            return Conversation { tokens: Vec::new(), state: backend.start(), checkpoints: Vec::new() };
        };
        // What would be forgotten may be another conversation that only starts the same, such as an agent's. It is
        // left alone when it is worth more than what is reused.
        let c = &mut self.conversations[i];
        if c.tokens.len() - usable > usable {
            return c.branch(backend, usable);
        }
        let mut c = self.conversations.remove(i);
        c.rewind(backend, usable);
        c
    }

    pub fn put(&mut self, conversation: Conversation<B>) {
        self.conversations.push(conversation);
        let mut used: usize = self.conversations.iter().map(Conversation::bytes).sum();
        // The last one stays even if it is too large by itself: the next request most likely continues it.
        while used > self.budget && self.conversations.len() > 1 {
            used -= self.conversations.remove(0).bytes();
        }
    }
}

impl<B: Backend> Conversation<B> {
    /// Remembers the current point.
    pub fn checkpoint(&mut self, backend: &B) {
        let at = self.tokens.len();
        if at == 0 || self.checkpoints.last().is_some_and(|(last, _)| *last == at) {
            return;
        }
        self.checkpoints.push((at, backend.checkpoint(&self.state)));
        if self.checkpoints.len() > CHECKPOINTS {
            // The first ends the instructions, which other conversations share.
            self.checkpoints.remove(1);
        }
    }

    /// How many tokens of `prompt` the state can be at, leaving at least one to read.
    fn usable(&self, prompt: &[u32]) -> usize {
        let same = self.tokens.iter().zip(prompt).take_while(|(a, b)| a == b).count();
        if same == self.tokens.len() && same < prompt.len() {
            return same;
        }
        let checkpoints = self.checkpoints.iter().map(|(at, _)| *at);
        checkpoints.filter(|&at| at <= same && at < prompt.len()).max().unwrap_or(0)
    }

    fn rewind(&mut self, backend: &B, to: usize) {
        if to < self.tokens.len()
            && let Some((_, checkpoint)) = self.checkpoints.iter().find(|(at, _)| *at == to)
        {
            backend.rewind(&mut self.state, checkpoint);
            self.tokens.truncate(to);
            self.checkpoints.retain(|(at, _)| *at <= to);
        }
    }

    fn branch(&self, backend: &B, at: usize) -> Self {
        let checkpoint = self.checkpoints.iter().find(|(n, _)| *n == at).map(|(_, c)| c);
        let mut branch = Self {
            tokens: self.tokens[..at].to_vec(),
            // `usable` gave `at`, and it is not the end, so there is a checkpoint.
            state: checkpoint.map_or_else(|| backend.start(), |c| backend.branch(&self.state, c)),
            checkpoints: Vec::new(),
        };
        branch.checkpoint(backend);
        branch
    }

    fn bytes(&self) -> usize {
        B::state_bytes(&self.state) + self.checkpoints.iter().map(|(_, c)| B::checkpoint_bytes(c)).sum::<usize>()
    }
}
