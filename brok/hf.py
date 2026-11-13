"""Load brok checkpoints and convert them to Hugging Face `LlamaForCausalLM`.

brok's model is architecturally a Llama: rotate-half RoPE, GQA (`repeat_interleave` matches
HF's `repeat_kv`), SwiGLU, RMSNorm, tied embeddings. Conversion only splits two fused weights:

    attn.kv      -> k_proj (first half of rows), v_proj (second half)
    mlp.gate_up  -> gate_proj (first half),      up_proj (second half)
"""

import torch

from .formatting import CHAT_TEMPLATE_JINJA, EOS, TOKENIZER_REPO
from .model import GPT, ModelConfig


def load_checkpoint(path, map_location="cpu"):
    """Returns (ModelConfig, model state_dict, raw checkpoint dict)."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    cfg = ckpt["config"]
    mcfg = ModelConfig(**{k: v for k, v in cfg.items() if k in ModelConfig.__dataclass_fields__})
    mcfg.max_seq_len = max(mcfg.max_seq_len, cfg.get("seq_len", 0))
    return mcfg, ckpt["model"], ckpt


def load_gpt(path, device="cpu"):
    mcfg, state, ckpt = load_checkpoint(path)
    model = GPT(mcfg)
    model.load_state_dict(state)
    return model.to(device).eval(), ckpt


def hf_config(mcfg: ModelConfig, eos_token_id: int, bos_token_id: int | None = None):
    from transformers import LlamaConfig

    return LlamaConfig(
        vocab_size=mcfg.vocab_size,
        hidden_size=mcfg.d_model,
        intermediate_size=mcfg.d_ff,
        num_hidden_layers=mcfg.n_layers,
        num_attention_heads=mcfg.n_heads,
        num_key_value_heads=mcfg.n_kv_heads,
        head_dim=mcfg.d_model // mcfg.n_heads,
        max_position_embeddings=mcfg.max_seq_len,
        rms_norm_eps=mcfg.norm_eps,
        rope_theta=mcfg.rope_theta,
        hidden_act="silu",
        attention_bias=False,
        mlp_bias=False,
        tie_word_embeddings=True,
        bos_token_id=bos_token_id,
        eos_token_id=eos_token_id,
        pad_token_id=eos_token_id,
    )


def to_hf_state_dict(state: dict, mcfg: ModelConfig) -> dict:
    kv_rows = mcfg.n_kv_heads * (mcfg.d_model // mcfg.n_heads)
    out = {"model.embed_tokens.weight": state["embed.weight"], "model.norm.weight": state["norm.weight"]}
    for i in range(mcfg.n_layers):
        b, h = f"blocks.{i}.", f"model.layers.{i}."
        k, v = state[b + "attn.kv.weight"].split(kv_rows, dim=0)
        gate, up = state[b + "mlp.gate_up.weight"].chunk(2, dim=0)
        out.update({
            h + "input_layernorm.weight": state[b + "attn_norm.weight"],
            h + "self_attn.q_proj.weight": state[b + "attn.q.weight"],
            h + "self_attn.k_proj.weight": k,
            h + "self_attn.v_proj.weight": v,
            h + "self_attn.o_proj.weight": state[b + "attn.o.weight"],
            h + "post_attention_layernorm.weight": state[b + "mlp_norm.weight"],
            h + "mlp.gate_proj.weight": gate,
            h + "mlp.up_proj.weight": up,
            h + "mlp.down_proj.weight": state[b + "mlp.down.weight"],
        })
    return {k: v.contiguous() for k, v in out.items()}


def hf_tokenizer():
    """The Baguettotron tokenizer with brok's chat template attached."""
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    tok = PreTrainedTokenizerFast(
        tokenizer_file=hf_hub_download(TOKENIZER_REPO, "tokenizer.json"),
        eos_token=EOS,
        pad_token=EOS,
        bos_token=None,
        clean_up_tokenization_spaces=False,
    )
    tok.chat_template = CHAT_TEMPLATE_JINJA
    return tok


def to_hf_model(path, dtype=torch.bfloat16):
    """Convert a brok .pt checkpoint to an in-memory LlamaForCausalLM. Returns (model, ckpt)."""
    from transformers import LlamaForCausalLM

    mcfg, state, ckpt = load_checkpoint(path)
    eos = hf_tokenizer().convert_tokens_to_ids(EOS)
    config = hf_config(mcfg, eos_token_id=eos)
    model = LlamaForCausalLM(config)  # not on "meta": RoPE's inv_freq buffer isn't in the state dict
    missing, unexpected = model.load_state_dict(to_hf_state_dict(state, mcfg), strict=False)
    missing = [k for k in missing if k != "lm_head.weight"]  # tied to embed_tokens
    if missing or unexpected:
        raise RuntimeError(f"conversion mismatch: missing={missing} unexpected={unexpected}")
    model.tie_weights()
    model.generation_config.eos_token_id = eos
    model.generation_config.pad_token_id = eos
    return model.to(dtype).eval(), ckpt
