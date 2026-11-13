#!/usr/bin/env python3
"""Supervised fine-tuning on chat conversations, with loss only on assistant tokens.

    python finetune.py --config configs/sft-smoke.json
    # or: --set init_from=runs/small-85m/latest.pt --set train_file=data/sft/train.jsonl ...

Data: JSONL, one conversation per line: {"messages": [...], "tools": [...] (optional)} in the
format `brok.formatting.render_chat` takes. A conversation with several user turns becomes one
example per user turn (each ending at the assistant turn(s) that answer it), so that every
assistant turn is trained with its reasoning visible (see the reasoning rule in formatting.py).
Examples longer than seq_len are dropped, not truncated, so targets are never cut off.

Batches are right-padded to the longest example. Like train.py, sampling is stateless (indices
depend only on seed/step), so stopping (Ctrl-C) and rerunning the same command resumes exactly.
Checkpoints have the same layout as pretraining checkpoints, so sample.py, export_hf.py and the
Inspect provider work on them unchanged.
"""

import argparse
import json
import math
import time
from contextlib import nullcontext
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from brok.formatting import chat_segments, load_tokenizer
from brok.hf import load_checkpoint
from brok.model import GPT
from train import StopFlag, lr_at, parse_value, save_checkpoint

IGNORE = -100

DEFAULTS = {
    "run_name": "sft",
    "init_from": None,  # pretrained checkpoint to start from (ignored when resuming)
    "train_file": None,
    "val_file": None,  # optional; otherwise val_frac of train_file is held out
    "val_frac": 0.02,
    "out_dir": "runs",
    "seed": 1337,
    "seq_len": 2048,
    "micro_batch": 8,
    "grad_accum": 4,
    "max_steps": 1000,
    "lr": 5e-5,
    "min_lr_frac": 0.0,
    "warmup_steps": 50,
    "decay_frac": 1.0,  # linear decay over the whole run after warmup
    "weight_decay": 0.0,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    "eval_interval": 100,
    "log_interval": 10,
    "ckpt_minutes": 15.0,
    "keep_every": 0,
    "device": "auto",
    "dtype": "bfloat16",
}


# ---------------------------------------------------------------------------- data

def split_turns(conv):
    """One example per user turn: prefixes ending just before the next user message."""
    msgs = conv["messages"]
    ends = [i for i in range(1, len(msgs) + 1) if i == len(msgs) or msgs[i]["role"] == "user"]
    out = []
    for end in ends:
        if msgs[end - 1]["role"] in ("assistant", "tool") and any(m["role"] == "assistant" for m in msgs[:end]):
            out.append({"messages": msgs[:end], "tools": conv.get("tools")})
    return out


def tokenize(conv, tok):
    """Returns (ids, labels) as int32 arrays; labels are IGNORE outside assistant targets."""
    ids, labels = [], []
    for text, is_target in chat_segments(conv["messages"], conv.get("tools")):
        seg = tok.encode(text, add_special_tokens=False).ids
        ids += seg
        labels += seg if is_target else [IGNORE] * len(seg)
    return np.array(ids, dtype=np.int32), np.array(labels, dtype=np.int32)


def load_examples(path, tok, seq_len):
    examples, dropped, no_target = [], 0, 0
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            for conv in split_turns(json.loads(line)):
                ids, labels = tokenize(conv, tok)
                if len(ids) > seq_len + 1:
                    dropped += 1
                elif (labels[1:] == IGNORE).all():
                    no_target += 1
                else:
                    examples.append((ids, labels))
    return examples, dropped, no_target


class SFTSampler:
    def __init__(self, examples, pad_id, seed):
        self.examples, self.pad_id, self.seed = examples, pad_id, seed

    def batch(self, batch_size, step, micro_step=0, device="cpu", indices=None):
        if indices is None:
            rng = np.random.default_rng([self.seed, step, micro_step])
            indices = rng.integers(0, len(self.examples), size=batch_size)
        rows = [self.examples[i] for i in indices]
        T = max(len(ids) for ids, _ in rows) - 1
        x = np.full((len(rows), T), self.pad_id, dtype=np.int64)
        y = np.full((len(rows), T), IGNORE, dtype=np.int64)
        for r, (ids, labels) in enumerate(rows):
            n = len(ids) - 1
            x[r, :n] = ids[:-1]
            y[r, :n] = labels[1:]
        x, y = torch.from_numpy(x), torch.from_numpy(y)
        if device != "cpu":
            x, y = x.pin_memory().to(device, non_blocking=True), y.pin_memory().to(device, non_blocking=True)
        return x, y


def masked_loss_sum(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.float().view(-1, logits.size(-1)), y.view(-1), ignore_index=IGNORE, reduction="sum")


# ---------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE")
    ap.add_argument("--fresh", action="store_true", help="ignore an existing run checkpoint")
    args = ap.parse_args()

    cfg = {**DEFAULTS, **(json.loads(Path(args.config).read_text()) if args.config else {})}
    overrides = {k: parse_value(v) for k, v in (kv.split("=", 1) for kv in args.set or [])}
    cfg.update(overrides)
    run_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "latest.pt"

    resume = ckpt_path.exists() and not args.fresh
    source = ckpt_path if resume else cfg["init_from"]
    if not source:
        raise SystemExit("Set init_from to a pretrained checkpoint.")
    mcfg, state, ckpt = load_checkpoint(source)
    if resume:
        cfg = {**ckpt["config"], **overrides}
        print(f"Resuming {run_dir} from step {ckpt['step']}")
    else:
        # Keep the base model's shape keys so the checkpoint is self-describing.
        cfg = {**{k: v for k, v in ckpt["config"].items() if k not in DEFAULTS}, **cfg}
        cfg["pretrain"] = {"from": str(source), "step": ckpt["step"], "tokens_seen": ckpt.get("tokens_seen", 0)}
    mcfg.max_seq_len = max(mcfg.max_seq_len, cfg["seq_len"])
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    on_gpu = device.startswith("cuda")
    dtype = getattr(torch, cfg["dtype"])
    amp = torch.autocast("cuda", dtype=dtype) if on_gpu and dtype != torch.float32 else nullcontext()

    torch.manual_seed(cfg["seed"])
    model = GPT(mcfg)
    model.load_state_dict(state)
    model.to(device).train()
    print(f"Model: {model.num_params() / 1e6:.1f}M params, from {source}")

    decay = [p for p in model.parameters() if p.dim() >= 2]
    no_decay = [p for p in model.parameters() if p.dim() < 2]
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]), **({"fused": True} if on_gpu else {}),
    )
    step, tokens_seen, train_seconds = 0, 0, 0.0
    if resume:
        opt.load_state_dict(ckpt["optimizer"])
        step, tokens_seen, train_seconds = ckpt["step"], ckpt["tokens_seen"], ckpt["train_seconds"]
    del ckpt, state

    # Data
    tok = load_tokenizer()
    pad_id = tok.token_to_id("<|im_end|>")
    train_ex, dropped, no_target = load_examples(cfg["train_file"], tok, cfg["seq_len"])
    if cfg["val_file"]:
        val_ex, _, _ = load_examples(cfg["val_file"], tok, cfg["seq_len"])
    else:
        perm = np.random.default_rng(cfg["seed"]).permutation(len(train_ex))
        n_val = max(1, int(len(train_ex) * cfg["val_frac"]))
        val_ex = [train_ex[i] for i in perm[:n_val]]
        train_ex = [train_ex[i] for i in perm[n_val:]]
    if not train_ex:
        raise SystemExit("No training examples (all too long, or no assistant turns?)")
    n_target = sum(int((lab[1:] != IGNORE).sum()) for _, lab in train_ex)
    print(f"Data: {len(train_ex):,} train / {len(val_ex):,} val examples, {n_target / 1e6:.2f}M target tokens "
          f"| dropped {dropped} too long, {no_target} without targets")
    train_data = SFTSampler(train_ex, pad_id, cfg["seed"])
    val_data = SFTSampler(val_ex, pad_id, cfg["seed"])

    @torch.no_grad()
    def evaluate():
        model.eval()
        total, count = 0.0, 0
        for i in range(0, len(val_ex), cfg["micro_batch"]):
            x, y = val_data.batch(0, 0, device=device, indices=range(i, min(i + cfg["micro_batch"], len(val_ex))))
            with amp:
                total += masked_loss_sum(model, x, y).item()
            count += int((y != IGNORE).sum())
        model.train()
        return total / max(count, 1)

    def checkpoint(reason):
        extra = {"tokens_seen": tokens_seen, "train_seconds": train_seconds}
        save_checkpoint(ckpt_path, model, opt, step, cfg, extra)
        if cfg["keep_every"] and reason == "keep":
            save_checkpoint(run_dir / f"step_{step:07d}.pt", model, opt, step, cfg, extra)
        print(f"[checkpoint] step {step} ({reason}) -> {ckpt_path}", flush=True)

    log = open(run_dir / "log.jsonl", "a")
    stop = StopFlag()
    last_ckpt, t_log, steps_since_log = time.time(), time.time(), 0
    if step == 0:
        val = evaluate()
        print(f"[eval] step 0 | val loss {val:.4f}", flush=True)
        log.write(json.dumps({"step": 0, "val_loss": val}) + "\n")

    while step < cfg["max_steps"] and not stop.requested:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr
        t0 = time.time()
        batches = [train_data.batch(cfg["micro_batch"], step, m, device=device) for m in range(cfg["grad_accum"])]
        n_tgt = sum(int((y != IGNORE).sum()) for _, y in batches)  # normalise over the whole step
        loss_acc = 0.0
        for x, y in batches:
            with amp:
                loss = masked_loss_sum(model, x, y) / n_tgt
            loss.backward()
            loss_acc += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        if on_gpu:
            torch.cuda.synchronize()
        train_seconds += time.time() - t0
        step += 1
        tokens_seen += sum(x.numel() for x, _ in batches)
        steps_since_log += 1

        if step % cfg["log_interval"] == 0 or step == 1:
            dt = (time.time() - t_log) / steps_since_log
            rec = {"step": step, "loss": loss_acc.item(), "lr": lr, "grad_norm": grad_norm.item(), "target_tokens": n_tgt}
            print(f"step {step:>6} | loss {rec['loss']:.4f} | lr {lr:.2e} | gnorm {rec['grad_norm']:.2f} | "
                  f"{dt:.2f}s/step | eta {(cfg['max_steps'] - step) * dt / 60:.1f}m", flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_log, steps_since_log = time.time(), 0

        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            val = evaluate()
            print(f"[eval] step {step} | val loss {val:.4f} | ppl {math.exp(min(val, 50)):.2f}", flush=True)
            log.write(json.dumps({"step": step, "val_loss": val}) + "\n")
            log.flush()

        if cfg["keep_every"] and step % cfg["keep_every"] == 0:
            checkpoint("keep")
            last_ckpt = time.time()
        elif time.time() - last_ckpt > cfg["ckpt_minutes"] * 60:
            checkpoint("timer")
            last_ckpt = time.time()

    checkpoint("stop" if stop.requested else "done")
    log.close()
    print(f"{'Paused' if stop.requested else 'Finished'} at step {step}/{cfg['max_steps']}")


if __name__ == "__main__":
    main()
