#!/usr/bin/env python3
"""Makes a tiny random Qwen4 model and the logits that the official implementation gives for it.

    pip install torch "transformers>=5.27" gguf
    python tools/qwen4_golden.py crates/fl-engine/tests/data/tiny.gguf

The file is a normal model (without a vocabulary), plus the tensors `test.tokens` (I32) and `test.logits` (F32,
one row per token). Its dimensions are small but all different, the indexer has to leave tokens out, and an end of
text cuts the n-grams.
"""
import pathlib
import sys

import numpy as np
import torch
from gguf import GGUFValueType, GGUFWriter
from transformers import Qwen4MoeForCausalLM, Qwen4MoeTextConfig

VOCAB, TOKENS, EOS = 96, 90, 7
c = Qwen4MoeTextConfig(
    vocab_size=VOCAB, hidden_size=40, num_hidden_layers=6, layer_types=(["linear_attention"] * 2 + ["full_attention"]) * 2,
    num_attention_heads=6, num_key_value_heads=2, head_dim=16, moe_intermediate_size=24, shared_expert_intermediate_size=28,
    num_experts=7, num_experts_per_tok=3, hc_count=3, hc_lowrank=12, linear_key_head_dim=8, linear_value_head_dim=8,
    linear_num_key_heads=2, linear_num_value_heads=6, linear_conv_kernel_dim=4, indexer_n_heads=5, indexer_head_dim=12,
    indexer_kv_heads=1, indexer_budget=16, indexer_compress_ratio=4, ple_layer_ids=[2], ple_embed_dim=32, ngram_size=3,
    heads_per_ngram=4, ngram_vocab_size_base=50, make_ngram_vocab_size_divisible_by=8, ple_conv_kernel_size=4,
    max_position_embeddings=1024, eos_token_id=EOS, bos_token_id=EOS, pad_token_id=None, rms_norm_eps=1e-6,
    full_attention_interval=3, output_gate_type="sigmoid", hidden_act="silu", mtp_num_hidden_layers=0,
    rope_parameters={"rope_type": "default", "rope_theta": 10000.0, "partial_rotary_factor": 0.5, "mrope_section": [2, 1, 1]},
    attn_implementation="eager")

torch.manual_seed(3)
model = Qwen4MoeForCausalLM(c).eval().float()
with torch.no_grad():
    for name, p in model.named_parameters():
        if "norm" in name or name.endswith(("dt_bias", "A_log")):
            p.copy_(torch.randn_like(p) * 0.3 + (1 if ".linear_attn.norm" in name else 0))
        else:       # large enough for every nonlinearity to matter
            p.copy_(torch.randn_like(p) * (4 / p.shape[-1]) ** 0.5)
        p.copy_(p.half().float())       # the file stores half precision
    tokens = torch.randint(0, VOCAB, (1, TOKENS))
    tokens[0, [20, 41, 42]] = EOS
    logits = model(tokens, use_cache=False).logits[0]
    # The official code must agree with itself when it reads the tokens in parts.
    first = model(tokens[:, :50], use_cache=True)
    rest = model(tokens[:, 50:], cache=first.cache, use_cache=True).logits[0]
    print("official code, in one part or two: largest difference", float((logits[50:] - rest).abs().max()))

w = {k: v.numpy() for k, v in model.state_dict().items()}
out = GGUFWriter(pathlib.Path(sys.argv[1]), "qwen4exp")
n_heads = 2 * c.heads_per_ngram
ngram = "model.layers.1.ple.ple_embedding."


def u32(key, value):
    out.add_uint32(f"qwen4exp.{key}", value)


out.add_name("tiny")
for key, value in {
    "block_count": c.num_hidden_layers, "context_length": 1024, "embedding_length": c.hidden_size,
    "attention.head_count": c.num_attention_heads, "attention.head_count_kv": c.num_key_value_heads,
    "attention.key_length": c.head_dim, "rope.dimension_count": c.head_dim // 2,
    "attention.indexer.head_count": c.indexer_n_heads, "attention.indexer.key_length": c.indexer_head_dim,
    "attention.indexer.top_k": c.indexer_budget, "ssm.state_size": c.linear_key_head_dim,
    "ssm.group_count": c.linear_num_key_heads, "ssm.time_step_rank": c.linear_num_value_heads,
    "ssm.conv_kernel": c.linear_conv_kernel_dim, "hyper_connection.count": c.hc_count,
    "hyper_connection.low_rank": c.hc_lowrank, "expert_count": c.num_experts, "expert_used_count": c.num_experts_per_tok,
    "expert_feed_forward_length": c.moe_intermediate_size,
    "expert_shared_feed_forward_length": c.shared_expert_intermediate_size, "ple.ngram_size": c.ngram_size,
    "ple.heads_per_ngram": c.heads_per_ngram, "embedding_length_per_layer_input": c.ple_embed_dim // n_heads,
    "ple.conv_kernel": c.ple_conv_kernel_size, "ple.eos_token_id": EOS,
}.items():
    u32(key, value)
out.add_float32("qwen4exp.attention.layer_norm_rms_epsilon", c.rms_norm_eps)
out.add_float32("qwen4exp.rope.freq_base", 10000.0)
out.add_array("qwen4exp.rope.dimension_sections", [2, 1, 1, 0])
out.add_array("qwen4exp.attention.compress_ratios",
              [0 if t == "linear_attention" else c.indexer_compress_ratio for t in c.layer_types])
out.add_array("qwen4exp.ple.layers", [1])
for key, name in {"layer_multipliers": "layer_multipliers", "head_offsets": "ngram_heads_offsets",
                  "head_vocab_sizes": "ngram_heads_vocab_sizes"}.items():
    out.add_key_value(f"qwen4exp.ple.{key}", [int(v) for v in w.pop(ngram + name)], GGUFValueType.ARRAY, sub_type=GGUFValueType.UINT64)


def add(name, value, exact=False):
    out.add_tensor(name, np.ascontiguousarray(value.astype(np.float32 if exact or value.ndim == 1 else np.float16)))


def by_value_head(x, dim):
    """Files put the value heads of one key head apart: first the first of each, then the second of each."""
    x = x.reshape(c.linear_num_key_heads, -1, dim, *x.shape[1:])
    return x.swapaxes(0, 1).reshape(-1, *x.shape[3:])


def mix(prefix, name, joined):
    add(f"{name}_norm.weight", 1 + w.pop(f"{prefix}.hc_norm.weight"))
    add(f"{name}_up.weight", w.pop(f"{prefix}.input_mix_weight_up.weight"))
    down = w.pop(f"{prefix}.input_mix_weight_down.weight")
    inject = w.pop(f"{prefix}.block_inject_weight.weight", None)
    if joined:
        add(f"{name}_down_inject.weight", np.concatenate([down, inject]))
    else:
        add(f"{name}_down.weight", down)
        if inject is not None:
            add(f"{name}_inject.weight", inject)


add("token_embd.weight", w.pop("model.embed_tokens.weight"))
add("output.weight", w.pop("lm_head.weight"))
add("per_layer_token_embd.weight", w.pop(ngram + "ngram_embedding.weight"))
mix("model.hyper_connection_mixer", "output_hc", False)
for i, kind in enumerate(c.layer_types):
    p, b = f"model.layers.{i}.", f"blk.{i}."
    joined = i % 2 == 0     # files come in both forms
    mix(p + "attn_hyper_connection", b + "hc_attn", joined)
    mix(p + "mlp_hyper_connection", b + "hc_ffn", joined)
    if kind == "linear_attention":
        a, dim, keys = p + "linear_attn.", c.linear_value_head_dim, 2 * c.linear_num_key_heads * c.linear_key_head_dim
        qkv = w.pop(a + "in_proj_qkv.weight")
        qkv = np.concatenate([qkv[:keys], by_value_head(qkv[keys:], dim)])
        gate = by_value_head(w.pop(a + "in_proj_z.weight"), dim)
        beta, alpha = (by_value_head(w.pop(f"{a}in_proj_{x}.weight"), 1) for x in "ba")
        if joined:
            add(b + "attn_qkv_gate.weight", np.concatenate([qkv, gate]))
            add(b + "ssm_beta_alpha.weight", np.concatenate([beta, alpha]))
        else:
            for name, x in (("attn_qkv", qkv), ("attn_gate", gate), ("ssm_beta", beta), ("ssm_alpha", alpha)):
                add(f"{b}{name}.weight", x)
        conv = w.pop(a + "conv1d.weight")[:, 0]
        add(b + "ssm_conv1d.weight", np.concatenate([conv[:keys], by_value_head(conv[keys:], dim)]))
        add(b + "ssm_a", by_value_head(-np.exp(w.pop(a + "A_log")), 1), exact=True)
        add(b + "ssm_dt.bias", by_value_head(w.pop(a + "dt_bias"), 1))
        add(b + "ssm_norm.weight", w.pop(a + "norm.weight"))
        add(b + "ssm_out.weight", by_value_head(w.pop(a + "out_proj.weight").T, dim).T)
    else:
        a = p + "self_attn."
        for name, x in (("attn_q", "q_proj"), ("attn_k", "k_proj"), ("attn_v", "v_proj"), ("attn_output", "o_proj")):
            add(f"{b}{name}.weight", w.pop(f"{a}{x}.weight"))
        qk, queries = w.pop(a + "indexer.index_qk_proj.weight"), c.indexer_n_heads * c.indexer_head_dim
        add(b + "indexer.q_proj.weight", qk[:queries])
        add(b + "indexer.k_proj.weight", qk[queries:])
        for name, x in (("attn_q_norm", "q_norm"), ("attn_k_norm", "k_norm"), ("indexer.q_norm", "indexer.q_layernorm"),
                        ("indexer.k_norm", "indexer.k_layernorm")):
            add(f"{b}{name}.weight", 1 + w.pop(f"{a}{x}.weight"))
    m = p + "mlp."
    add(b + "ffn_gate_inp.weight", w.pop(m + "gate.weight"))
    add(b + "ffn_gate_inp_shexp.weight", w.pop(m + "shared_expert_gate.weight")[0])
    experts = m + "experts."
    gate_up = w.pop(experts + "gate_up_proj")
    add(b + "ffn_gate_exps.weight", gate_up[:, :c.moe_intermediate_size])
    add(b + "ffn_up_exps.weight", gate_up[:, c.moe_intermediate_size:])
    add(b + "ffn_down_exps.weight", w.pop(experts + "down_proj"))
    for x in ("gate", "up", "down"):
        add(f"{b}ffn_{x}_shexp.weight", w.pop(f"{m}shared_expert.{x}_proj.weight"))
    if i == 1:
        for x in ("key", "value"):
            add(f"{b}ple_{x}.weight", w.pop(f"{p}ple.{x}_proj.weight"))
        for x in ("key", "query", "conv"):
            add(f"{b}ple_norm_{x}.weight", 1 + w.pop(f"{p}ple.norm_{x}.weight"))
        add(b + "ple_conv1d.weight", w.pop(p + "ple.conv1d.weight")[:, 0])
assert not w, f"not written: {list(w)}"
out.add_tensor("test.tokens", tokens[0].numpy().astype(np.int32))
add("test.logits", logits.numpy(), exact=True)
out.write_header_to_file()
out.write_kv_data_to_file()
out.write_tensors_to_file()
print("spread of the logits", float(logits.std()))
