#!/usr/bin/env python3
"""Pretrain a small LM on tokenized SYNTH shards. Safe to stop and resume at any time.

    python train.py --config configs/small-85m.json          # start (or resume) a run
    Ctrl-C  /  kill -INT <pid>  /  kill <pid>                 # save a checkpoint and exit
    python train.py --config configs/small-85m.json          # same command resumes

Overrides: --set key=value (repeatable), e.g. --set max_steps=60000 --set micro_batch=16
On resume the run's saved config is used, with --set overrides applied on top (handy for
extending max_steps). Model-shape keys cannot change mid-run.

Continued pretraining (e.g. context extension): set init_from to another run's checkpoint.
A new run starts from its weights with a fresh optimizer, LR schedule and token count. Model
keys missing from the config are taken from that checkpoint; rope_theta and seq_len may differ.
"""

import argparse
import json
import math
import os
import signal
import time
from contextlib import nullcontext
from dataclasses import fields
from pathlib import Path

import torch
import torch.nn.functional as F
from dotenv import load_dotenv

# Pick up HF_TOKEN (etc.) from the repo's .env; real environment variables take precedence.
load_dotenv(Path(__file__).resolve().parent / ".env")

from brok.data import TokenSampler
from brok.model import GPT, ModelConfig

MODEL_KEYS = {f.name for f in fields(ModelConfig)}

DEFAULTS = {
    "run_name": "default",
    "init_from": None,  # checkpoint to take initial weights from (new runs only)
    "data_dir": "data",
    "out_dir": "runs",
    "seed": 1337,
    "seq_len": 1024,
    "micro_batch": 16,
    "grad_accum": 16,
    "max_steps": 40000,
    "lr": 1.5e-3,
    "min_lr_frac": 0.0,
    "warmup_steps": 1000,
    "decay_frac": 0.2,  # WSD schedule: linear decay over the final 20% of steps
    "weight_decay": 0.1,
    "beta1": 0.9,
    "beta2": 0.95,
    "grad_clip": 1.0,
    "eval_interval": 1000,
    "eval_batches": 50,
    "log_interval": 10,
    "ckpt_minutes": 15.0,  # also checkpoint on a timer, so a crash loses little work
    "keep_every": 10000,  # keep a permanent snapshot every N steps (0 = never)
    "compile": True,
    "device": "auto",
    "dtype": "bfloat16",
    # Periodic generations on fixed prompts, to watch the model learn. Printed and appended to
    # runs/<run_name>/samples.jsonl. Same seed every time, so changes come from the weights.
    "sample_every_tokens": 100_000_000,  # 0 = off
    "sample_prompts": [
        "Why is the sky blue?",
        "What is the capital of France, and what is it known for?",
        "Explain how photosynthesis works.",
        "Write a short poem about the ocean.",
        "If I have 3 apples and buy 5 more, then eat 2, how many do I have?",
        "Who wrote Pride and Prejudice?",
    ],
    "sample_max_new_tokens": 256,
    "sample_temperature": 0.7,
    "sample_top_k": 50,
    "sample_repetition_penalty": 1.1,
}


# ---------------------------------------------------------------------------- config

def parse_value(v):
    try:
        return json.loads(v)
    except json.JSONDecodeError:
        return v


def load_config(args):
    cfg = dict(DEFAULTS)
    if args.config:
        cfg.update(json.loads(Path(args.config).read_text()))
    overrides = {}
    for kv in args.set or []:
        k, v = kv.split("=", 1)
        overrides[k] = parse_value(v)
    cfg.update(overrides)
    return cfg, overrides


# ---------------------------------------------------------------------------- schedule

def lr_at(step, cfg):
    """Warmup -> constant -> linear decay (WSD). Stable phase makes extending runs easy."""
    peak, floor = cfg["lr"], cfg["lr"] * cfg["min_lr_frac"]
    if step < cfg["warmup_steps"]:
        return peak * (step + 1) / cfg["warmup_steps"]
    decay_start = int(cfg["max_steps"] * (1 - cfg["decay_frac"]))
    if step < decay_start:
        return peak
    frac = (step - decay_start) / max(1, cfg["max_steps"] - decay_start)
    return floor + (peak - floor) * (1 - min(frac, 1.0))


# ---------------------------------------------------------------------------- checkpoints

def save_checkpoint(path, model, opt, step, cfg, extra):
    tmp = path.with_suffix(".tmp")
    torch.save(
        {"model": model.state_dict(), "optimizer": opt.state_dict(), "step": step, "config": cfg, **extra},
        tmp,
    )
    os.replace(tmp, path)  # atomic: never leaves a half-written latest.pt


class StopFlag:
    """First Ctrl-C/SIGTERM: finish the current step, checkpoint, exit. Second: exit now."""

    def __init__(self):
        self.requested = False
        signal.signal(signal.SIGINT, self._handle)
        signal.signal(signal.SIGTERM, self._handle)

    def _handle(self, signum, frame):
        if self.requested:
            raise KeyboardInterrupt
        self.requested = True
        print("\n[stop requested] finishing this step and saving a checkpoint... (again to force quit)", flush=True)


# ---------------------------------------------------------------------------- main

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", help="JSON config file")
    ap.add_argument("--set", action="append", metavar="KEY=VALUE")
    ap.add_argument("--fresh", action="store_true", help="ignore any existing checkpoint (does not delete it)")
    args = ap.parse_args()

    cfg, overrides = load_config(args)
    run_dir = Path(cfg["out_dir"]) / cfg["run_name"]
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = run_dir / "latest.pt"

    ckpt, init = None, None
    if ckpt_path.exists() and not args.fresh:
        ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        saved = ckpt["config"]
        changed = {k for k in MODEL_KEYS if k in overrides and overrides[k] != saved.get(k)}
        if changed:
            raise SystemExit(f"Cannot change model shape on resume: {sorted(changed)}. Use a new run_name.")
        cfg = {**DEFAULTS, **saved, **overrides}  # DEFAULTS: keys added since the run started
        print(f"Resuming {run_dir} from step {ckpt['step']}")
    elif cfg["init_from"]:
        init = torch.load(cfg["init_from"], map_location="cpu", weights_only=False)
        src = init["config"]
        for k in MODEL_KEYS - {"max_seq_len"}:  # max_seq_len follows seq_len below
            if k not in cfg and k in src:
                cfg[k] = src[k]
        shape_keys = MODEL_KEYS - {"max_seq_len", "rope_theta", "norm_eps"}
        clash = {k: (src[k], cfg[k]) for k in shape_keys if k in src and src[k] != cfg[k]}
        if clash:
            raise SystemExit(f"init_from has a different model shape (source, config): {clash}")
        cfg["init_source"] = {"path": str(cfg["init_from"]), "step": init["step"],
                              "tokens_seen": init.get("tokens_seen", 0), "rope_theta": src.get("rope_theta", 10000.0),
                              "seq_len": src.get("seq_len")}
        print(f"Initializing from {cfg['init_from']} (step {init['step']}, "
              f"rope_theta {cfg['init_source']['rope_theta']:g} -> {cfg.get('rope_theta', 10000.0):g}, "
              f"seq_len {cfg['init_source']['seq_len']} -> {cfg['seq_len']})")
    (run_dir / "config.json").write_text(json.dumps(cfg, indent=2))

    # Device / precision
    device = cfg["device"]
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"  # ROCm GPUs appear as "cuda"
    on_gpu = device.startswith("cuda")
    if on_gpu:
        torch.backends.cuda.matmul.allow_tf32 = True
        print(f"GPU: {torch.cuda.get_device_name(0)} (HIP {torch.version.hip})")
    dtype = getattr(torch, cfg["dtype"])
    amp = torch.autocast("cuda", dtype=dtype) if on_gpu and dtype != torch.float32 else nullcontext()

    # Model
    mcfg = ModelConfig(**{k: cfg[k] for k in MODEL_KEYS if k in cfg})
    mcfg.max_seq_len = max(mcfg.max_seq_len, cfg["seq_len"])
    torch.manual_seed(cfg["seed"])
    model = GPT(mcfg).to(device)
    print(f"Model: {model.num_params() / 1e6:.1f}M params ({model.num_params(True) / 1e6:.1f}M non-embedding)")

    decay = [p for n, p in model.named_parameters() if p.dim() >= 2]
    no_decay = [p for n, p in model.named_parameters() if p.dim() < 2]
    opt_kwargs = dict(lr=cfg["lr"], betas=(cfg["beta1"], cfg["beta2"]))
    if on_gpu:
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(
        [{"params": decay, "weight_decay": cfg["weight_decay"]}, {"params": no_decay, "weight_decay": 0.0}],
        **opt_kwargs,
    )

    step, tokens_seen, train_seconds = 0, 0, 0.0
    if ckpt is not None:
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        step, tokens_seen, train_seconds = ckpt["step"], ckpt["tokens_seen"], ckpt["train_seconds"]
        del ckpt
    elif init is not None:
        model.load_state_dict(init["model"])  # RoPE tables are buffers rebuilt from rope_theta
        del init

    fwd_model = torch.compile(model) if cfg["compile"] and on_gpu else model

    # Data
    train_data = TokenSampler(cfg["data_dir"], "train", cfg["seq_len"], seed=cfg["seed"])
    val_data = TokenSampler(cfg["data_dir"], "val", cfg["seq_len"], seed=cfg["seed"] + 1)
    tokens_per_step = cfg["micro_batch"] * cfg["grad_accum"] * cfg["seq_len"]
    print(
        f"Data: {train_data.num_tokens / 1e9:.2f}B train tokens, {val_data.num_tokens / 1e6:.1f}M val | "
        f"{tokens_per_step:,} tokens/step -> {cfg['max_steps'] * tokens_per_step / 1e9:.2f}B tokens total"
    )

    # Validation loss is also reported per 1024-token span of position, so a context extension
    # shows whether late positions (beyond the old context) are as good as early ones.
    span = 1024
    n_spans = cfg["seq_len"] // span if cfg["seq_len"] > span and cfg["seq_len"] % span == 0 else 1

    @torch.no_grad()
    def evaluate():
        fwd_model.eval()
        total = torch.zeros(n_spans, device=device)
        for i in range(cfg["eval_batches"]):  # same batches every time -> comparable numbers
            x, y = val_data.batch(cfg["micro_batch"], step=0, micro_step=i, device=device)
            with amp:
                logits = fwd_model(x)
            loss = F.cross_entropy(logits.float().flatten(0, 1), y.flatten(), reduction="none")
            total += loss.view(x.size(0), n_spans, -1).mean(dim=(0, 2))
            del logits, loss
        fwd_model.train()
        by_span = (total / cfg["eval_batches"]).tolist()
        return sum(by_span) / n_spans, by_span

    def log_eval():
        val, by_span = evaluate()
        rec = {"step": step, "val_loss": val}
        msg = f"[eval] step {step} | val loss {val:.4f} | ppl {math.exp(val):.2f}"
        if n_spans > 1:
            rec["val_loss_by_pos"] = by_span
            msg += " | by 1k span: " + " ".join(f"{v:.3f}" for v in by_span)
        print(msg, flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    tok = None
    if cfg["sample_every_tokens"] and cfg["sample_prompts"]:
        from brok.formatting import EOS, format_prompt, load_tokenizer

        tok = load_tokenizer()
        sample_ids = [tok.encode(format_prompt(p), add_special_tokens=False).ids for p in cfg["sample_prompts"]]
        stop_id = tok.token_to_id(EOS)

    @torch.no_grad()
    def write_samples():
        model.eval()  # uncompiled model: generation's growing lengths would keep recompiling
        t0 = time.time()
        print(f"[samples] step {step} | {tokens_seen / 1e6:,.0f}M tokens", flush=True)
        with torch.random.fork_rng(devices=[device] if on_gpu else []):
            torch.manual_seed(cfg["seed"])
            for prompt, ids in zip(cfg["sample_prompts"], sample_ids):
                idx = torch.tensor([ids], device=device)
                with amp:
                    out = model.generate(
                        idx, cfg["sample_max_new_tokens"], cfg["sample_temperature"], cfg["sample_top_k"],
                        stop_token=stop_id, repetition_penalty=cfg["sample_repetition_penalty"],
                    )
                text = tok.decode(out[0, len(ids):].tolist(), skip_special_tokens=False)
                print(f"--- {prompt}\n{text}\n", flush=True)
                samples_log.write(json.dumps({"step": step, "tokens": tokens_seen, "prompt": prompt, "output": text}) + "\n")
        samples_log.flush()
        model.train()
        elapsed = time.time() - t0
        print(f"[samples] done in {elapsed:.1f}s", flush=True)
        return elapsed

    def checkpoint(reason):
        extra = {"tokens_seen": tokens_seen, "train_seconds": train_seconds}
        save_checkpoint(ckpt_path, model, opt, step, cfg, extra)
        if cfg["keep_every"] and reason == "keep":
            save_checkpoint(run_dir / f"step_{step:07d}.pt", model, opt, step, cfg, extra)
        print(f"[checkpoint] step {step} ({reason}) -> {ckpt_path}", flush=True)

    log = open(run_dir / "log.jsonl", "a")
    samples_log = open(run_dir / "samples.jsonl", "a") if tok else None
    stop = StopFlag()
    flops_per_step = model.flops_per_token(cfg["seq_len"]) * tokens_per_step
    last_ckpt = time.time()
    t_log, steps_since_log = time.time(), 0

    if step == 0 and cfg["init_from"]:
        log_eval()  # baseline: the source weights at the new context length and rope_theta

    fwd_model.train()
    while step < cfg["max_steps"] and not stop.requested:
        lr = lr_at(step, cfg)
        for g in opt.param_groups:
            g["lr"] = lr

        t0 = time.time()
        loss_acc = 0.0
        for micro in range(cfg["grad_accum"]):
            x, y = train_data.batch(cfg["micro_batch"], step, micro, device=device)
            with amp:
                _, loss = fwd_model(x, y)
            (loss / cfg["grad_accum"]).backward()
            loss_acc += loss.detach()
        grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
        opt.step()
        opt.zero_grad(set_to_none=True)
        if on_gpu:
            torch.cuda.synchronize()
        train_seconds += time.time() - t0
        step += 1
        tokens_seen += tokens_per_step
        steps_since_log += 1

        if step % cfg["log_interval"] == 0 or step == 1:
            dt = (time.time() - t_log) / steps_since_log
            rec = {
                "step": step,
                "loss": (loss_acc / cfg["grad_accum"]).item(),
                "lr": lr,
                "grad_norm": grad_norm.item(),
                "tok_per_s": tokens_per_step / dt,
                "tflops": flops_per_step / dt / 1e12,
                "tokens": tokens_seen,
            }
            eta_h = (cfg["max_steps"] - step) * dt / 3600
            print(
                f"step {step:>7} | loss {rec['loss']:.4f} | lr {lr:.2e} | gnorm {rec['grad_norm']:.2f} | "
                f"{rec['tok_per_s'] / 1e3:,.1f}k tok/s | {rec['tflops']:.1f} TFLOPS | eta {eta_h:.1f}h",
                flush=True,
            )
            log.write(json.dumps(rec) + "\n")
            log.flush()
            t_log, steps_since_log = time.time(), 0

        if step % cfg["eval_interval"] == 0 or step == cfg["max_steps"]:
            log_eval()

        every = cfg["sample_every_tokens"]
        if tok and (tokens_seen // every > (tokens_seen - tokens_per_step) // every or step == cfg["max_steps"]):
            t_log += write_samples()  # keep generation time out of the throughput numbers

        if cfg["keep_every"] and step % cfg["keep_every"] == 0:
            checkpoint("keep")
            last_ckpt = time.time()
        elif time.time() - last_ckpt > cfg["ckpt_minutes"] * 60:
            checkpoint("timer")
            last_ckpt = time.time()

    checkpoint("stop" if stop.requested else "done")
    log.close()
    if samples_log:
        samples_log.close()
    hours = train_seconds / 3600
    print(f"{'Paused' if stop.requested else 'Finished'} at step {step}/{cfg['max_steps']} "
          f"({tokens_seen / 1e9:.2f}B tokens, {hours:.1f}h of training so far)")


if __name__ == "__main__":
    main()
