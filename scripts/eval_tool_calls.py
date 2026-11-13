#!/usr/bin/env python3
"""Capability check: does a checkpoint emit valid, correct tool calls?

    python scripts/eval_tool_calls.py runs/sft-smoke/latest.pt data/sft/toy_eval.jsonl

Eval file: JSONL of {"messages": [...], "tools": [...], "expected": {"name", "arguments"} | null}
(null = the model should answer without calling a tool). Generates greedily and reports:

    format_ok   the completion closed </think> and ended with <|im_end|>
    valid       every <tool_call> parsed as JSON with a name and object arguments
    decision    called a tool exactly when one was expected
    name        called the expected tool (first call)
    exact       the first call's name and arguments match exactly
"""

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from brok.formatting import EOS, parse_completion, render_chat  # noqa: E402
from brok.hf import hf_tokenizer, to_hf_model  # noqa: E402


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("checkpoint")
    ap.add_argument("eval_file")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--show", type=int, default=3, help="print this many raw completions")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    model, ckpt = to_hf_model(args.checkpoint)
    model.to(args.device)
    tok = hf_tokenizer()
    stop_ids = [tok.convert_tokens_to_ids(EOS), tok.convert_tokens_to_ids("<|im_start|>")]
    rows = [json.loads(line) for line in open(args.eval_file) if line.strip()][: args.limit]

    counts = dict(format_ok=0, valid=0, decision=0, name=0, exact=0)
    n_expect_call = 0
    for i, row in enumerate(rows):
        prompt = render_chat(row["messages"], row.get("tools"), add_generation_prompt=True)
        ids = tok(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"].to(args.device)
        with torch.no_grad():
            out = model.generate(ids, attention_mask=torch.ones_like(ids), max_new_tokens=args.max_new_tokens,
                                 do_sample=False, eos_token_id=stop_ids, pad_token_id=stop_ids[0])
        text = tok.decode(out[0, ids.shape[1]:], skip_special_tokens=False)
        p = parse_completion(text)
        calls, exp = p["tool_calls"], row.get("expected")
        counts["format_ok"] += "</think>" in text and text.endswith(EOS)
        counts["valid"] += all("error" not in c for c in calls)
        counts["decision"] += bool(calls) == bool(exp)
        if exp:
            n_expect_call += 1
            first = calls[0] if calls else {}
            counts["name"] += first.get("name") == exp["name"]
            counts["exact"] += first.get("name") == exp["name"] and first.get("arguments") == exp["arguments"]
        if i < args.show:
            print(f"--- {row['messages'][-1]['content']!r} expected {exp}\n{text}\n")

    n = len(rows)
    print(f"checkpoint {args.checkpoint} (step {ckpt['step']}), {n} prompts ({n_expect_call} expecting a call)")
    for k, v in counts.items():
        denom = n_expect_call if k in ("name", "exact") else n
        print(f"  {k:<10} {v / max(denom, 1):6.1%}  ({v}/{denom})")


if __name__ == "__main__":
    main()
