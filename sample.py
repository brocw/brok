#!/usr/bin/env python3
"""Generate a response from a checkpoint.

    python sample.py runs/small-85m/latest.pt "Why is the sky blue?"
"""

import argparse

import torch

from brok.formatting import EOS, format_prompt, load_tokenizer
from brok.hf import load_gpt


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("checkpoint")
    ap.add_argument("prompt")
    ap.add_argument("--max-new-tokens", type=int, default=512)
    ap.add_argument("--temperature", type=float, default=0.7)
    ap.add_argument("--top-k", type=int, default=50)
    ap.add_argument("--repetition-penalty", type=float, default=1.1, help="1.0 disables it")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, ckpt = load_gpt(args.checkpoint, args.device)
    print(f"[step {ckpt['step']}, {ckpt['tokens_seen'] / 1e9:.2f}B tokens seen]\n")

    tok = load_tokenizer()
    ids = tok.encode(format_prompt(args.prompt), add_special_tokens=False).ids
    idx = torch.tensor([ids], device=args.device)
    out = model.generate(idx, args.max_new_tokens, args.temperature, args.top_k, stop_token=tok.token_to_id(EOS),
                         repetition_penalty=args.repetition_penalty)
    print(tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=False))


if __name__ == "__main__":
    main()
