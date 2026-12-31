"""Compares two files of logits: compare.py VOCABULARY_SIZE OURS REFERENCE"""

import sys

import numpy as np

vocab = int(sys.argv[1])
ours, ref = (np.memmap(f, np.float32, "r").reshape(-1, vocab) for f in sys.argv[2:4])
assert ours.shape == ref.shape, f"{len(ours)} and {len(ref)} tokens"


def log_softmax(x):
    x = x.astype(np.float64) - x.max()
    return x - np.log(np.exp(x).sum())


kl = []
for a, b in zip(ours, ref):
    a, b = log_softmax(a), log_softmax(b)
    kl.append((np.exp(b) * (b - a)).sum())
same = sum(int(a.argmax() == b.argmax()) for a, b in zip(ours, ref))
largest = max(np.abs(a - b).max() for a, b in zip(ours, ref))
print(f"{len(ours)} tokens: {same} equal choices, largest logit difference {largest:.2g}, "
      f"KL mean {np.mean(kl):.2g}, max {max(kl):.2g} at token {int(np.argmax(kl))}")
