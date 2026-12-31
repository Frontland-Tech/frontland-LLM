#!/usr/bin/env python3
"""Writes how the official code lays out conversations, for ours to be compared with.

    python tools/chat_golden.py encoding_qwen4.py crates/fl-server/tests/data/chat.json
    python tools/chat_golden.py chat_template.jinja crates/fl-server/tests/data/chat-flash-next.json

Both sources are in the models' repositories on Hugging Face; the second needs `pip install transformers jinja2`.
Each case is a request in OpenAI's form and what it gives. For Qwen4 that is the segments: their text, and whether
markers in it count. For Flash-Next, whose template joins everything, it is the text.
"""
import importlib.util
import json
import sys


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

# What the template refuses, or lays out in another way on purpose, is left out: see `flash_next.rs`.
SYSTEM = {"role": "system", "content": " Seja breve.\n"}
FLASH_NEXT = [
    {"messages": [user("Olá")]},
    {"messages": [user(" Olá.\n\n")], "reasoning_effort": "off"},
    {"messages": [user("Olá")], "reasoning_effort": "medium"},
    {"messages": [user("Olá")], "reasoning_effort": "high", "tools": [READ]},
    {"messages": [SYSTEM, user("Olá")], "reasoning_effort": "low"},
    {"messages": [SYSTEM, {"role": "developer", "content": "Sempre."}, user("Olá")], "reasoning_effort": "off"},
    {"messages": [SYSTEM, {"role": "system", "content": " "}, user("Olá")], "tools": [READ, READ]},
    {"messages": [user("Leia"), CALLS, result("a", "um.\n"), result("b", " dois}\n\n"), user("E?")], "tools": [READ]},
    {"messages": [user("Leia"), {**CALLS, "content": None}, result("a", "um"), result("b", "")], "reasoning_effort": "off"},
    {"messages": [user("1"), {"role": "assistant", "content": "\x1c um! \u00a0"}, user("2"), {
        "role": "assistant", "content": "x", "tool_calls": [call("c", "now", {})]}, result("c", "3")]},
    {"messages": [user([{"type": "text", "text": " a"}, {"type": "text", "text": "b. "}]), {
        "role": "assistant", "content": "c", "reasoning_content": " d\n"}, user("")]},
]

out = []
if sys.argv[1].endswith(".jinja"):
    from transformers.utils.chat_template_utils import render_jinja_template
    for request in FLASH_NEXT:
        messages = json.loads(json.dumps(request["messages"]))
        for message in messages:        # the template wants the arguments parsed
            for c in message.get("tool_calls", []):
                c["function"]["arguments"] = json.loads(c["function"]["arguments"])
        effort = request.get("reasoning_effort")
        options = {"enable_thinking": False} if effort == "off" else {"reasoning_effort": effort} if effort else {}
        texts, _ = render_jinja_template([messages], request.get("tools"), chat_template=open(sys.argv[1]).read(),
                                         add_generation_prompt=True, **options)
        out.append({"request": request, "text": texts[0]})
    CASES = []
else:
    spec = importlib.util.spec_from_file_location("encoding", sys.argv[1])
    encoding = importlib.util.module_from_spec(spec)
    sys.modules["encoding"] = encoding
    spec.loader.exec_module(encoding)
for request in CASES:
    encoder = encoding.Qwen4ChatEncoder(None)
    segments = encoder.encode(request["messages"], request.get("tools"), add_generation_prompt=True,
                              reasoning_effort=request.get("reasoning_effort"))
    out.append({"request": request, "segments": [[s.text, s.allow_special] for s in segments if s.text]})
with open(sys.argv[2], "w", encoding="utf-8") as f:
    json.dump(out, f, ensure_ascii=False, indent=1)
    f.write("\n")
print(len(out), "cases")
