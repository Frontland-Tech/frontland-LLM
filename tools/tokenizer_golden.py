#!/usr/bin/env python3
"""Writes token ids from Hugging Face's `tokenizers`, for the Rust tokenizer to be compared with.

    pip install "tokenizers<1"      (1.0 has no trainers)
    python tools/tokenizer_golden.py OUT.gguf [--cases N] [--vocab N] [--seed N] [--corpus FILE ...]

A small byte-level BPE vocabulary is trained with Qwen's splitting rule, so no model download is needed.
The committed file is made with the defaults. OUT is a GGUF without tensors: the vocabulary under the usual
keys, then `test.texts` and, for each PRE (`qwen4`, and `qwen35`, which normalizes to NFC) and each of
`parsed` (markers become their tokens) and `plain` (they are text), `test.PRE.*.lengths` and
`test.PRE.*.ids` (all texts' ids, one after another).
"""
import argparse
import json
import pathlib
import random
import struct

from tokenizers import AddedToken, Regex, Tokenizer, models, normalizers, pre_tokenizers, trainers

RULE = (r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?[\p{L}\p{M}]+|\p{N}| ?[^\s\p{L}\p{M}\p{N}]+[\r\n]*"
        r"|\s*[\r\n]+|\s+(?!\S)|\s+")
CONTROL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>"]
USER_DEFINED = ["<think>", "</think>", "<tool_call>", "</tool_call>"]
SEED_TEXT = """
A engine lê o modelo, separa o texto em palavras e junta os bytes em tokens. Não é difícil, mas é fácil errar.
The engine reads the model, splits text into words and merges bytes into tokens. It's easy, but we'll test it.
fn main() {\n    let x = vec![1, 2, 3];\n\tif x.len() > 2 {\r\n        println!("{}", x[0]);\n    }\n}\n
def soma(a, b):\n    return a + b  # comentário\n\n\nfor i in range(100):\n    print(i, soma(i, i * 2))\n
{"name": "read_file", "arguments": {"path": "/home/user/projeto/src/main.rs", "limit": 200}}
Привет, мир! Как дела? 你好，世界。今天天气很好。 こんにちは世界。 안녕하세요 세계. مرحبا بالعالم. שלום עולם. नमस्ते दुनिया। สวัสดีชาวโลก
""" * 4
CURATED = [
    "", " ", "  ", "\n", "\r\n", "a", " a", "a ", "   a", "a   ", "a  \n  b", "\t\tx\n\n\ny  ", "\u00a0a\u00a0\u00a0b", "\u3000\u3000日本",
    "It's we'LL I'D they'Re x'v 'tis 'ſ", "1234567890 ١٢٣ Ⅷ ½", "e\u0301 é cafe\u0301s नमस्ते", "\u0301start", "👩‍👩‍👧‍👦 🇧🇷!!\n\n",
    "...\n\n\n  ...", "a\u0085b\u2028c\u001cd\x0b\x0ce", "\x00\x01\x7f", "<|im_start|>user\nOlá<|im_end|>\n", "<|im_<|im_end|>end|>",
    "<think>\nhum\n</think>\n\nok", "x<tool_call>{}</tool_call>y", "aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa", "\ufffd\ufeff\U0010ffff",
]
PIECES = ["a", "e", "the", "não", "'s", "'LL", "'", " ", "  ", "\t", "\n", "\r", "\r\n", "\u00a0", "\u3000", "\u0301", "1", "42", "٣", "½",
          "!", "(", "){", "->", "ç", "é", "你", "世界", "ни", "ス", "न", "ม", "้", "😀", "\u200d", "\u0085", "\u2028", "\x00", "_", "ǅ",
          "ß", "İ", "ſ", "<|im_end|>", "<think>", "<|", "|>", "\ue000", "\U000e0100"]


def write_gguf(path, meta):
    def text(s):
        b = s.encode()
        return struct.pack("<Q", len(b)) + b

    out = [b"GGUF", struct.pack("<IQQ", 3, 0, len(meta))]
    for key, v in meta.items():
        out.append(text(key))
        if isinstance(v, str):
            out += [struct.pack("<I", 8), text(v)]
        elif isinstance(v[0], str):
            out += [struct.pack("<IIQ", 9, 8, len(v)), *map(text, v)]
        else:
            out += [struct.pack("<IIQ", 9, 5, len(v)), struct.pack("<%di" % len(v), *v)]
    out.append(b"\0" * 32)
    path.write_bytes(b"".join(out))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("out", type=pathlib.Path)
    p.add_argument("--cases", type=int, default=400)
    p.add_argument("--vocab", type=int, default=900)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--corpus", type=pathlib.Path, nargs="*", default=[])
    a = p.parse_args()

    corpus = [SEED_TEXT] + [f.read_text(encoding="utf-8", errors="replace") for f in a.corpus]
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.Sequence([
        pre_tokenizers.Split(Regex(RULE), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False, use_regex=False)])
    tok.train_from_iterator(corpus, trainers.BpeTrainer(
        vocab_size=a.vocab, initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False))
    base = tok.get_vocab_size()

    rng = random.Random(a.seed)
    texts = CURATED + corpus
    texts += ["".join(rng.choices(PIECES, k=rng.randint(1, 30))) for _ in range(a.cases)]
    tests = {}

    def encode(name):
        for pre, normalizer in (("qwen4", normalizers.Sequence([])), ("qwen35", normalizers.NFC())):
            tok.normalizer = normalizer
            ids = [e.ids for e in tok.encode_batch(texts, add_special_tokens=False)]
            tests[f"test.{pre}.{name}.lengths"] = [len(i) for i in ids]
            tests[f"test.{pre}.{name}.ids"] = [i for seq in ids for i in seq]

    encode("plain")     # no markers added yet
    tok.add_special_tokens([AddedToken(t, special=True, normalized=False) for t in CONTROL])
    tok.add_tokens([AddedToken(t, special=False, normalized=False) for t in USER_DEFINED])

    encode("parsed")
    n = tok.get_vocab_size()
    write_gguf(a.out, {
        "tokenizer.ggml.model": "gpt2",
        "tokenizer.ggml.pre": "qwen4",
        "tokenizer.ggml.tokens": [tok.id_to_token(i) for i in range(n)],
        "tokenizer.ggml.token_type": [1] * base + [3] * len(CONTROL) + [4] * len(USER_DEFINED),
        "tokenizer.ggml.merges": [" ".join(m) if not isinstance(m, str) else m
                                  for m in json.loads(tok.to_str())["model"]["merges"]],
        "test.texts": texts,
        **tests,
    })
    print(f"{len(texts)} texts, {sum(len(v) for k, v in tests.items() if k.endswith("ids"))} ids, vocabulary {n}")


if __name__ == "__main__":
    main()
