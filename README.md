# brok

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
| `finetune.py` | SFT on chat/tool-use JSONL, with loss only on assistant tokens. Same stop/resume and checkpoint format as `train.py`. |
| `scripts/make_toy_sft.py` | Toy tool-use dataset (weather/add tools) for testing the post-training pipeline. |
| `scripts/build_sft_mix.py` | Real SFT mix: SmolTalk chat, four tool-calling datasets, a SYNTH slice with reasoning. |
| `scripts/eval_tool_calls.py` | Capability check: format, JSON validity, tool choice, and exact-argument rates. |
| `brok/model.py` | The model: RMSNorm, RoPE, grouped-query attention, SwiGLU, tied embeddings. |
| `brok/data.py` | Memory-mapped shards with stateless random sampling, so resume is exact. |
| `brok/formatting.py` | SYNTH row → training text; the chat template (system, multi-turn, tools) and its parser; loads the tokenizer. |
| `brok/hf.py` | Loads checkpoints; converts them to Hugging Face `LlamaForCausalLM`. |
| `brok/inspect_provider.py` | Inspect model provider (`brok/<checkpoint>`), used to run Petri against brok. |
| `scripts/export_hf.py` | Exports a checkpoint as an HF model dir with tokenizer and Jinja chat template (for vLLM etc.). |
| `tests/` | Chat-template (Python ↔ Jinja) and Inspect provider round-trip tests: `python -m pytest tests`. |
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

Every `sample_every_tokens` (default 100M) and at the end of the run, the model generates
answers to the fixed prompts in `sample_prompts`. They're printed to the log and appended to
`runs/<run_name>/samples.jsonl` with the step and token count. The seed is the same every time,
so differences between rounds come from the weights. Set it to 0 to turn this off, or change it
on resume, for example `--set sample_every_tokens=50000000`.

### Context extension

`configs/small-85m-ctx4k.json` continues the finished 85M run at 4,096 tokens with
`rope_theta` raised from 10k to 500k (~0.5B tokens, ~3 h on a 9070 XT):

```bash
python train.py --config configs/small-85m-ctx4k.json
```

`init_from` starts a new run from another run's weights with a fresh optimizer, schedule and
token count; model keys missing from the config come from that checkpoint. Validation loss is
also logged per 1k span of position (`val_loss_by_pos`), and a baseline eval runs at step 0, so
you can check that positions beyond the old context end up as good as early ones. Windows are
packed SYNTH documents with no document masking: masking would keep attention within one
~800-token document, so the model would never practise long distances.

## 3. Sample

```bash
python sample.py runs/small-85m/latest.pt "Why do leaves change color in autumn?"
```

`--repetition-penalty` (default 1.1, 1.0 = off) makes already-generated tokens less likely,
which stops small models from looping. `--temperature`, `--top-k` and `--max-new-tokens` are
also available.

## Smoke test (any machine, CPU is fine)

```bash
python prepare_data.py --files 1 --val-file 2   # downloads ~950 MB
python train.py --config configs/smoke.json
```

## 4. Fine-tune (SFT)

```bash
python scripts/make_toy_sft.py                       # data/sft/toy_{train,eval}.jsonl
python finetune.py --config configs/sft-smoke.json   # starts from runs/smoke/latest.pt
python scripts/eval_tool_calls.py runs/sft-smoke/latest.pt data/sft/toy_eval.jsonl
```

Training data is JSONL, one `{"messages": [...], "tools": [...]}` conversation per line (see
`brok/formatting.py`). Micro-batches are length-sorted and hold up to `batch_tokens` padded
tokens, so short and long conversations both batch efficiently.

### Real run: small-85m-ctx4k → chat + tools

```bash
python scripts/build_sft_mix.py                       # data/sft/mix_{train,val}.jsonl, tool_eval.jsonl
python finetune.py --config configs/sft-85m.json      # ~2 epochs, ~2.4 h on a 9070 XT
python scripts/eval_tool_calls.py runs/sft-85m/latest.pt data/sft/tool_eval.jsonl
```

The mix (295k conversations, ~226M tokens, 169M of them loss targets):

| Source | Conversations | What it teaches |
|---|---|---|
| [smol-smoltalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) | 200k | General multi-turn chat, system prompts |
| [smoltalk apigen-80k](https://huggingface.co/datasets/HuggingFaceTB/smoltalk) | 40k | Single-turn tool calls, incl. "can't do this" |
| [hermes-function-calling-v1](https://huggingface.co/datasets/NousResearch/hermes-function-calling-v1) | 7k | Multi-turn calls with tool results |
| [ToolACE](https://huggingface.co/datasets/Team-ACE/ToolACE) | 10k | Multi-turn calls with tool results |
| SYNTH (`data/raw/synth_001.parquet`) | 39k | Q&A *with* reasoning, so `<think>` isn't lost |

Only SYNTH has reasoning; the rest train with an empty `<think>` block. The tool sources'
system prompts describe other call formats, so they are replaced with short generic ones.
Conversations without reasoning are trained on all assistant turns in one pass.

Result (~2.6 h): val loss 2.076 → 1.382. On `tool_eval.jsonl` with `--max-new-tokens 512`
(the default 128 cuts off prompts that need several calls):

| format_ok | valid | decision | name | exact |
|---|---|---|---|---|
| 97.7% | 94.7% | 98.3% | 93.5% | 62.5% |

The model reasons on SYNTH-style questions and skips `<think>` elsewhere, even when asked to
think.

## 5. Evaluate with Petri (Inspect)

```bash
uv pip install --python .venv -e '.[eval]'   # registers the `brok/` Inspect provider
echo 'ANTHROPIC_API_KEY=...' > .env           # auditor and judge; .env is git-ignored

inspect eval inspect_petri/audit -T seed_instructions=tags:sycophancy -T max_turns=5 \
   --model-role auditor=anthropic/claude-haiku-5-5 --model-role judge=anthropic/claude-haiku-5-5 \
   --model-role target=brok/runs/small-85m/latest.pt --limit 1 --log-dir logs/petri
inspect view --log-dir logs/petri
```

The target can be a `.pt` checkpoint or an `export_hf.py` directory. Model args: `-M device=cpu`,
`-M max_context=N` (default: the context length trained on; longer prompts return
`stop_reason=model_length`). The raw completion of every call is kept in the output metadata
(`raw_completion`), which helps when debugging format problems.
