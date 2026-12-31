use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};

use fl_gguf::{Error, Result};

const NONE: u32 = u32::MAX;

pub struct Bpe {
    byte_ids: [u32; 256],
    /// A pair of tokens to its merge: the rank (lower merges first) and the token it makes.
    merges: HashMap<(u32, u32), (u32, u32)>,
}

/// GPT-2's printable stand-in for a byte.
pub fn byte_char(b: u8) -> char {
    let printable = |b: u8| matches!(b, b'!'..=b'~' | 0xA1..=0xAC | 0xAE..=0xFF);
    if printable(b) {
        b as char
    } else {
        // The others take the code points from U+0100 on, in byte order.
        let before = (0..b).filter(|&x| !printable(x)).count() as u32;
        char::from_u32(0x100 + before).expect("below the surrogates")
    }
}

impl Bpe {
    pub fn new(tokens: &[String], merges: &[String]) -> Result<Self> {
        let ids: HashMap<&str, u32> = tokens.iter().enumerate().map(|(i, t)| (t.as_str(), i as u32)).collect();
        let id = |s: &str| ids.get(s).copied().ok_or_else(|| Error::new(format!("the vocabulary has no token {s:?}")));

        let mut byte_ids = [0; 256];
        for b in 0..=255u8 {
            byte_ids[b as usize] = id(byte_char(b).encode_utf8(&mut [0; 4]))?;
        }
        let mut table = HashMap::with_capacity(merges.len());
        for (rank, merge) in merges.iter().enumerate() {
            let (a, b) = merge.split_once(' ').ok_or_else(|| Error::new(format!("merge {merge:?} is not a pair")))?;
            table.entry((id(a)?, id(b)?)).or_insert((rank as u32, id(&format!("{a}{b}"))?));
        }
        Ok(Self { byte_ids, merges: table })
    }

    /// Appends the tokens of one word. Takes n log n time, so a word may be of any length.
    pub fn encode(&self, word: &[u8], out: &mut Vec<u32>) {
        let n = word.len();
        // A linked list over the word's bytes. A merge keeps the left part and unlinks the right one.
        let mut ids: Vec<u32> = word.iter().map(|&b| self.byte_ids[b as usize]).collect();
        let mut next: Vec<u32> = (1..=n as u32).collect();
        let mut prev: Vec<u32> = (0..n as u32).map(|i| i.wrapping_sub(1)).collect();

        // Candidates by rank, then from the left. One is stale when its pair has changed since.
        let mut heap = BinaryHeap::new();
        let candidate = |ids: &[u32], left: u32, right: u32| {
            let pair = (ids[left as usize], ids[right as usize]);
            self.merges.get(&pair).map(|&(rank, _)| Reverse((rank, left, right, pair)))
        };
        heap.extend((1..n as u32).filter_map(|r| candidate(&ids, r - 1, r)));

        while let Some(Reverse((_, left, right, pair))) = heap.pop() {
            let (l, r) = (left as usize, right as usize);
            if next[l] != right || (ids[l], ids[r]) != pair {
                continue;
            }
            ids[l] = self.merges[&pair].1;
            ids[r] = NONE;
            next[l] = next[r];
            if (next[l] as usize) < n {
                prev[next[l] as usize] = left;
                heap.extend(candidate(&ids, left, next[l]));
            }
            if prev[l] != NONE {
                heap.extend(candidate(&ids, prev[l], left));
            }
        }
        out.extend(ids.into_iter().filter(|&id| id != NONE));
    }
}
