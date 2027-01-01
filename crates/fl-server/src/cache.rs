//! Keeps the states of past conversations, so that a request reads only what is new in its prompt.

use crate::Backend;

/// Checkpoints kept for each conversation.
const CHECKPOINTS: usize = 6;

/// Conversations with fewer tokens are quick to read again.
const SHORT: usize = 4096;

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
        // One stays even if it is too large by itself: the next request most likely continues it.
        while used > self.budget && self.conversations.len() > 1 {
            used -= self.conversations.remove(self.least_useful()).bytes();
        }
    }

    /// Agents send short requests beside a long conversation, which must not cost it its place. So the older short ones
    /// go first, then the older long ones, and the long one used last only goes when a long one takes its place.
    fn least_useful(&self) -> usize {
        let newest = self.conversations.len() - 1;
        let is_short = |c: &Conversation<B>| c.tokens.len() < SHORT;
        let older = &self.conversations[..newest];
        let last_long = self.conversations.iter().rposition(|c| !is_short(c));
        let short = older.iter().position(is_short);
        short.or_else(|| (0..newest).find(|&i| Some(i) != last_long)).unwrap_or(newest)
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

#[cfg(test)]
mod tests {
    use super::*;

    /// A state is only its size.
    struct Sizes;

    impl Backend for Sizes {
        type State = usize;
        type Checkpoint = usize;

        fn start(&self) -> usize {
            0
        }
        fn read(&self, state: &mut usize, tokens: &[u32]) -> Result<Vec<f32>, String> {
            *state += tokens.len();
            Ok(Vec::new())
        }
        fn checkpoint(&self, state: &usize) -> usize {
            *state
        }
        fn rewind(&self, state: &mut usize, to: &usize) {
            *state = *to;
        }
        fn branch(&self, _: &usize, at: &usize) -> usize {
            *at
        }
        fn state_bytes(state: &usize) -> usize {
            *state
        }
        fn checkpoint_bytes(_: &usize) -> usize {
            0
        }
    }

    /// The lengths of the conversations that stay after ones of `lengths`, in order of use.
    fn kept(budget: usize, lengths: &[usize]) -> Vec<usize> {
        let mut cache = Cache::<Sizes>::new(budget);
        for &n in lengths {
            cache.put(Conversation { tokens: vec![0; n], state: n, checkpoints: Vec::new() });
        }
        cache.conversations.iter().map(|c| c.tokens.len()).collect()
    }

    #[test]
    fn short_conversations_do_not_cost_a_long_one_its_place() {
        assert_eq!(kept(10_500, &[10_000, 300, 301, 302]), [10_000, 302]);
        assert_eq!(kept(10_000, &[10_000, 300]), [10_000]);
        // A long one that was left behind does give way.
        assert_eq!(kept(20_000, &[9_000, 10_000, 1_001, 1_002]), [10_000, 1_001, 1_002]);
    }

    #[test]
    fn the_last_long_conversation_stays() {
        assert_eq!(kept(10_500, &[10_000, 300, 9_000]), [9_000]);
        assert_eq!(kept(20_000, &[9_000, 300, 9_001, 9_002]), [9_001, 9_002]);
        assert_eq!(kept(0, &[300, 9_000]), [9_000]);
        assert_eq!(kept(0, &[300, 301]), [301]);
    }
}
