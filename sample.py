#!/usr/bin/env python3
"""Generate a response from a checkpoint.

    python sample.py runs/small-85m/latest.pt "Why is the sky blue?"
"""

import argparse

import torch

from synthlm.formatting import EOS, format_prompt, load_tokenizer
from synthlm.model import GPT, ModelConfig


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("prompt")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    cfg = ckpt["config"]
    mcfg = ModelConfig(**{k: v for k, v in cfg.items() if k in ModelConfig.__dataclass_fields__})
    mcfg.max_seq_len = max(mcfg.max_seq_len, cfg["seq_len"])
    model = GPT(mcfg)
    model.load_state_dict(ckpt["model"])
    model.to(args.device).eval()
    print(f"[step {ckpt['step']}, {ckpt['tokens_seen'] / 1e9:.2f}B tokens seen]\n")

    tok = load_tokenizer()
    ids = tok.encode(format_prompt(args.prompt), add_special_tokens=False).ids
    idx = torch.tensor([ids], device=args.device)
    out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k, stop_token=tok.token_to_id(EOS))
    print(tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    main()
