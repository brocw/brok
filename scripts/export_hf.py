#!/usr/bin/env python3
"""Export a brok checkpoint as a Hugging Face Llama model (weights, config, tokenizer, chat template).

    python scripts/export_hf.py runs/smoke/latest.pt exports/smoke

The result loads with `AutoModelForCausalLM` / `AutoTokenizer` and can be served by vLLM:

    vllm serve exports/smoke --enable-auto-tool-choice --tool-call-parser hermes

Before saving, this checks that the HF model's logits match brok's own model.
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brok.hf import hf_tokenizer, load_gpt, to_hf_model  # noqa: E402


def check_logits(ckpt_path, hf_model, seq_len=128):
    gpt, _ = load_gpt(ckpt_path)
    idx = torch.randint(0, gpt.cfg.vocab_size, (2, min(seq_len, gpt.cfg.max_seq_len)), generator=torch.Generator().manual_seed(0))
    with torch.no_grad():
        ref = gpt(idx).float()
        got = hf_model.float()(idx).logits.float()
    err = (ref - got).abs().max().item()
    if err > 1e-3 * max(1.0, ref.abs().max().item()):
        raise SystemExit(f"logit mismatch between brok and HF model: max abs diff {err:.3e}")
    return err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("out_dir")
    ap.add_argument("--dtype", default="bfloat16", choices=["bfloat16", "float16", "float32"])
    args = ap.parse_args()

    model, ckpt = to_hf_model(args.checkpoint, dtype=torch.float32)
    err = check_logits(args.checkpoint, model)
    print(f"logits match brok (max abs diff {err:.2e})")

    out = Path(args.out_dir)
    model.to(getattr(torch, args.dtype)).save_pretrained(out)
    hf_tokenizer().save_pretrained(out)
    print(f"exported step {ckpt['step']} ({ckpt.get('tokens_seen', 0) / 1e9:.2f}B tokens) -> {out}")


if __name__ == "__main__":
    main()
