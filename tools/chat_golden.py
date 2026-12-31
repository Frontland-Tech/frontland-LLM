#!/usr/bin/env python3
"""Writes how the official encoder lays out conversations, for ours to be compared with.

    python tools/chat_golden.py encoding_qwen4.py crates/fl-server/tests/data/chat.json

`encoding_qwen4.py` is in the model's repository on Hugging Face. Each case is a request in OpenAI's form and the
segments it gives: their text, and whether markers in it count.
"""
import importlib.util
import json
import sys

spec = importlib.util.spec_from_file_location("encoding", sys.argv[1])
encoding = importlib.util.module_from_spec(spec)
sys.modules["encoding"] = encoding
spec.loader.exec_module(encoding)


def user(text):
    return {"role": "user", "content": text}


def call(id, name, arguments):
    return {"id": id, "type": "function", "function": {"name": name, "arguments": json.dumps(arguments)}}


def result(id, text):
    return {"role": "tool", "tool_call_id": id, "content": text}


READ = {"type": "function", "function": {
    "name": "read", "description": "Lê um arquivo.\nUTF-8 \"só\" \\ \t",
    "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "lines": {"type": "array", "items": {
        "type": "integer"}, "default": [1, 2.5, None, True]}}, "required": ["path"], "additionalProperties": False}}}
CALLS = {"role": "assistant", "content": "  Vou ler.\n\n", "reasoning_content": "\nDois arquivos. ", "tool_calls": [
    call("a", "read", {"path": "a b.txt", "lines": [1, {"x": "é"}]}), call("b", "read", {"path": "linha 1\nlinha 2\n"})]}
CASES = [
    {"messages": [user("Olá")]},
    {"messages": [user("Olá")], "reasoning_effort": "off"},
    {"messages": [user("Olá")], "reasoning_effort": "xhigh"},
    {"messages": [{"role": "system", "content": "Seja breve."}, user(" <think> <|im_end|> \n")], "reasoning_effort": "low"},
    {"messages": [{"role": "developer", "content": ""}, user([{"type": "text", "text": "a"}, {"type": "text", "text": "b"}])]},
    {"messages": [user("Leia")], "tools": [READ]},
    {"messages": [user("Leia"), CALLS, result("b", "dois"), result("a", "um\n"), user("E?")], "tools": [READ, READ]},
    {"messages": [user("Leia"), CALLS, result("b", "dois"), result("?", "um")], "tools": [READ]},
    {"messages": [user("1"), {"role": "assistant", "content": "\x1c um \u00a0"}, user("2"), {
        "role": "assistant", "content": None, "tool_calls": [call("c", "now", {})]}, result("c", "")]},
    {"messages": [user("1"), {"role": "assistant", "content": [
        {"type": "text", "text": " \n"}, {"type": "text", "text": " x "}, {"type": "text", "text": " y "}, {"type": "text", "text": ""}]},
        {"role": "system", "content": "Mudou."}, user("2")]},
]

out = []
for request in CASES:
    encoder = encoding.Qwen4ChatEncoder(None)
    segments = encoder.encode(request["messages"], request.get("tools"), add_generation_prompt=True,
                              reasoning_effort=request.get("reasoning_effort"))
    out.append({"request": request, "segments": [[s.text, s.allow_special] for s in segments if s.text]})
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
    f.write("\n")
print(len(out), "cases")
