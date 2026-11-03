# synth-lm

Pretrain a small Llama-style language model from scratch on [PleIAs/SYNTH](https://huggingface.co/datasets/PleIAs/SYNTH)
on a single consumer GPU (target: AMD RX 9070 XT, 16 GB, ROCm). The scripts also run on CPU,
but only for smoke tests.

Training can be **stopped and resumed at any time**, so you can use the machine in between.

## Layout

| Path | What it does |
|---|---|
| `prepare_data.py` | Downloads SYNTH parquet files and tokenizes them into `data/{train,val}/*.bin` (uint16). Resumable. |
| `train.py` | Training loop: bf16 autocast, AdamW, warmup-stable-decay LR, checkpoint/resume. |
| `sample.py` | Generates a response from a checkpoint. |
| `synthlm/model.py` | The model: RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings. |
| `synthlm/data.py` | Memory-mapped shards with stateless random sampling, so resume is exact. |
| `synthlm/formatting.py` | Turns a SYNTH row into text in Baguettotron's chat format; loads the tokenizer. |
| `scripts/check_gpu.py` | Verifies that PyTorch sees the GPU and benchmarks bf16 matmul. |
| `configs/*.json` | Run configs (see below). |

The tokenizer is PleIAs' own (from `PleIAs/Baguettotron`, 65,536 tokens). Because the vocab
fits in 16 bits, token ids are stored as uint16 (2 bytes per token).

## Setup on the GPU machine (Arch + RX 9070 XT)

The 9070 XT (RDNA4, `gfx1201`) needs ROCm 6.4.1 or newer.

```bash
# The user needs GPU access
sudo usermod -aG render,video $USER   # then log out and back in

python -m venv .venv && source .venv/bin/activate
# Get the current ROCm index URL from https://pytorch.org/get-started/locally/
pip install torch --index-url https://download.pytorch.org/whl/rocm6.4
pip install -r requirements.txt

python scripts/check_gpu.py
```

If there's no ROCm wheel for your Python version, use an older Python (for example 3.12 via
`uv venv --python 3.12`).

## 1. Prepare data

SYNTH is 500 parquet files of about 470 MB each (~236 GB total). Each file holds roughly
136k rows, or ~110M tokens. All of SYNTH is roughly 55B tokens, about 85% of them English.

```bash
python prepare_data.py --files 1-100 --delete-parquet   # ~9B English tokens, ~18 GB on disk
```

- `--lang en` is the default. For models this small, a single language is probably the better
  use of capacity. Use `--lang all` to keep everything.
- File 500 is held out as validation data (the first 10M tokens).
- Shards are written atomically and skipped if they already exist. Ctrl-C and rerun freely.
- You can add more files later (`--files 101-200`), even partway through a training run. New
  shards are picked up when training resumes.

## 2. Train

```bash
python train.py --config configs/small-85m.json
```

| Config | Params | Tokens planned | Notes |
|---|---|---|---|
| `smoke.json` | 9M | trivial | Checks that the pipeline works. Runs on CPU in about a minute. |
| `small-85m.json` | 84M | 10.5B | Start here. Expect a few days on a 9070 XT. |
| `deep-320m.json` | 321M | 31.5B | Same shape as Baguettotron (80 layers × 576 wide). Expect weeks. |

The batch sizes and learning rates are reasonable first guesses, not tuned values. Check
throughput (`tok/s`, `TFLOPS`, `eta` in the log line) during the first few minutes and adjust.
If you run out of memory, lower `micro_batch` and raise `grad_accum` by the same factor; the
effective batch stays the same.

Override any setting with `--set`, for example
`--set micro_batch=16 --set grad_accum=16 --set run_name=try2`.

### Stopping and resuming

- **Stop:** press **Ctrl-C** once, or run `kill <pid>` (sends SIGTERM). The script finishes its
  current step, writes `runs/<run_name>/latest.pt`, and exits. Press Ctrl-C a second time to
  quit immediately; you lose at most `ckpt_minutes` (default 15) of work.
- **Resume:** run the exact same command. It picks up at the saved step with the same optimizer
  state, LR schedule position, and data order.
- **Train longer:** `--set max_steps=80000` on resume. The LR schedule is warmup → constant →
  linear decay over the final 20% (`decay_frac`), so extending a run before decay starts is
  seamless.
- **Snapshots:** `keep_every` (default 10,000 steps) saves permanent snapshots alongside
  `latest.pt`.
- **Start over:** use a new `run_name`, or pass `--fresh`. `--fresh` doesn't delete anything,
  but the next checkpoint overwrites `latest.pt`.
- A crash or power loss is fine too: you resume from the most recent timed checkpoint.

To run training detached from the terminal, for example while gaming:

```bash
nohup python train.py --config configs/small-85m.json > train.out 2>&1 &
tail -f train.out
kill %1          # or: pkill -f train.py  -> graceful save + exit
```

Training uses nearly all of the GPU. Stop it before gaming or any other GPU-heavy work, and
resume afterwards.

### Logs

`runs/<run_name>/log.jsonl` records the loss, LR, grad norm, throughput, and periodic validation
loss as one JSON object per line.

## 3. Sample

```bash
python sample.py runs/small-85m/latest.pt "Why do leaves change color in autumn?"
```

## Smoke test (any machine, CPU is fine)

```bash
python prepare_data.py --files 1 --val-file 2   # downloads ~950 MB
python train.py --config configs/smoke.json
```
