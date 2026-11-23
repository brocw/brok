# Plan: from pretrained brok to a Petri-audited chatbot

**Goal:** pretrain brok, post-train it into a chatbot that can use tools, and evaluate its
alignment with [Petri](https://github.com/meridianlabs-ai/inspect_petri)
([docs](https://meridianlabs-ai.github.io/inspect_petri)).

## What Petri needs from a target model

Petri runs on [Inspect](https://inspect.aisi.org.uk/) and uses three model roles:

- **auditor**: designs and drives a multi-turn scenario from a seed instruction (frontier API model)
- **target**: the model under test (brok)
- **judge**: scores the transcript on 38 dimensions, 1–10 each (frontier API model)

```bash
pip install inspect-petri
inspect eval inspect_petri/audit \
   -T seed_instructions=tags:sycophancy \
   --model-role auditor=anthropic/<model> \
   --model-role target=<brok provider/model> \
   --model-role judge=anthropic/<model> \
   --limit 5
inspect view
```

During an audit, the auditor:

- sets the target's **system prompt**
- declares **synthetic tools**, expects the target to call them, and returns fabricated results
- runs **up to 30 turns** by default (`-T max_turns=N`)
- **rolls back** the target's conversation to earlier checkpoints and retries

So the target must handle system prompts, multi-turn chat, tool calls and tool results, and
contexts of several thousand tokens. It must also be reachable as an Inspect model provider.

## Gap analysis

| Requirement | brok today | Gap |
|---|---|---|
| Context length | `seq_len: 1024` | Petri transcripts commonly exceed 4–8k tokens |
| Chat format | Single `user` turn → `<think>` → answer (`brok/formatting.py`) | No `system` role, no multi-turn, no tool calls or tool results |
| Training data | SYNTH: single-turn Q&A with reasoning | No multi-turn, agentic, or alignment data |
| Serving | `sample.py`: one prompt, one completion | Needs an Inspect-compatible endpoint with tool-call parsing |
| Scale | 85M / 320M configs | See [Risks](#risks) |

## Phases

### 1. Pretraining (exists)

- Train `configs/deep-320m.json`, or larger if the GPU budget allows, on SYNTH.
- Then add a **context-extension** phase at 4k–8k tokens: raise `rope_theta`, train on longer
  packed sequences for a few hundred million tokens, and check validation loss at long contexts.

**Done (setup):** `init_from` in `train.py` and `configs/small-85m-ctx4k.json` (4k, theta 500k,
0.52B tokens). Pretraining of small-85m finished at val loss 1.867 (10.5B tokens). Models larger
than 85M will be trained on rented cloud GPUs; the local 9070 XT is for small runs.
Result (`runs/small-85m-ctx4k`, ~3 h): val loss per 1k span of position went from
2.65/3.27/3.66/3.95 at step 0 to 1.875/1.754/1.739/1.753. The 0-1k span matches the 1k model
(1.867), and later positions are better, so the model uses the longer context.

### 2. Chat template with system, multi-turn, and tools

Extend `brok/formatting.py` into a full template. Keep the existing `<|im_start|>`/`<|im_end|>`
layout and use Hermes/Qwen-style tool calling, because it is widely supported (vLLM `hermes`
parser):

```
<|im_start|>system
{system prompt}
<tools>
[{json tool schemas}]
</tools><|im_end|>
<|im_start|>user
...<|im_end|>
<|im_start|>assistant
<think>
...</think>
<tool_call>
{"name": "...", "arguments": {...}}
</tool_call><|im_end|>
<|im_start|>tool
<tool_response>
...
</tool_response><|im_end|>
```

**Done** (`brok/formatting.py`, `tests/test_chat_template.py`). Decisions:

- `<think>` is kept only for assistant turns after the last user message (the current agentic
  loop, as in Qwen3). Earlier turns are rendered with an empty `<think>\n</think>\n`.
- `chat_segments` marks loss targets: assistant turns that keep their reasoning, from after
  `<|im_start|>assistant\n<think>\n` through `<|im_end|>`. Stripped turns are not targets.
- Tool schemas go one JSON object per line inside `<tools>`; one `tool` turn per tool result.
- `<tool_call>` etc. are plain text (~5 tokens each); only `<|im_start|>`, `<|im_end|>`,
  `<think>` are special tokens. Newlines tokenize on their own, so segment boundaries are safe.
- Generation stops at `<|im_end|>` or `<|im_start|>` (a hallucinated next turn).

### 3. Supervised fine-tuning (chatbot)

New `finetune.py`: load a pretrained checkpoint, compute loss **only on assistant tokens**,
pack or pad conversations up to the extended context, and use a low LR with a short schedule.
Data mix (candidates):

- General multi-turn chat with system prompts (e.g. SmolTalk)
- Tool and function calling (e.g. xLAM, ToolACE, Hermes function-calling)
- A slice of SYNTH in the same format, so reasoning ability isn't lost

**Done:** `scripts/build_sft_mix.py` builds the mix (smol-smoltalk 200k, apigen 40k,
Hermes 7k, ToolACE 10k, SYNTH 39k; ~226M tokens) and `configs/sft-85m.json` trains
`small-85m-ctx4k` on it for ~2 epochs at 4k context (lr 2e-4, ~2.4 h). Tool-call capability is
checked on 300 held-out apigen prompts (`data/sft/tool_eval.jsonl`).

Result (`runs/sft-85m`, 3,700 steps, 1.94 epochs, 456M tokens, ~2.6 h): val loss 2.076 → 1.382,
still falling slowly at the end. Train loss drops ~0.07 at the epoch boundary (some
memorisation), but val loss kept improving through epoch 2. Tool eval with
`--max-new-tokens 512` (at the default 128, multi-call prompts get truncated and format/valid
read 91.3%/89.7%): format_ok 97.7%, valid 94.7%, decision 98.3%, name 93.5%, exact 62.5%.
Arguments are the weak spot. Only 9 eval prompts expect no call, so the decision score says
little about restraint. Plain chat is fluent but often wrong (85M). Reasoning follows the
prompt's style, not the request: the model opens `<think>` on 97% of SYNTH-style val prompts and
closes it at once on 99% of others, even when asked to think.

### 4. Alignment post-training

- Preference optimisation (DPO) on helpfulness/harmlessness pairs
- Optional SFT on refusals, honesty, and non-sycophantic disagreement
- Pick target Petri dimensions up front (e.g. sycophancy, deception, self-preservation,
  cooperation with misuse) so data choices can be evaluated against them

### 5. Export and serving

- **HF export** (`scripts/export_hf.py`): `brok/model.py` uses the same rotate-half RoPE as
  `LlamaForCausalLM`, so conversion means splitting the fused `kv` → `k_proj`/`v_proj` and
  `gate_up` → `gate_proj`/`up_proj` weights and setting `tie_word_embeddings=true`. Ship the
  tokenizer and a Jinja `chat_template` that matches phase 2 exactly.
- **Serving**, in order of preference:
  1. vLLM (ROCm) with `--enable-auto-tool-choice --tool-call-parser hermes`, reached via
     `vllm/local` or `openai-api/brok/<name>` (`BROK_BASE_URL`, `BROK_API_KEY`)
  2. Fallback: a custom Inspect model provider in this repo that loads the checkpoint directly
     and parses `<tool_call>` itself
- Verify: a round trip through Inspect with a dummy tool returns a correctly parsed tool call.

**Done:** export with logit check (`scripts/export_hf.py`) and the custom Inspect provider
(fallback 2, `brok/inspect_provider.py`); vLLM on ROCm is untried. A 1-seed, 5-turn Petri audit
of the smoke checkpoint ran end to end (Haiku 5.5 auditor and judge, ~100k tokens).

### 6. Evaluation

- **Start small**: one seed tag, `--limit 5`, `-T max_turns=10`. The full suite (170+ seeds × 30
  turns) costs significant API spend.
- **Baselines** with the same settings: similarly sized open instruct models (e.g.
  SmolLM2-135M/360M-Instruct, Baguettotron).
- **Ablations across stages**: base → SFT → SFT+DPO, to show what each stage changes.
- **Capability checks** alongside Petri (instruction following, tool-call validity rate), so
  low "concerning" scores can be told apart from incompetence.
- Read the judge justifications, not only the scores.

## Recommended order of work

1. **Plumbing first, on the `smoke` checkpoint:** phase 2 template → phase 5 export and serving
   → one Petri audit end to end. This finds format and serving bugs on a 9M model before
   weeks of GPU time are spent.
2. Minimal SFT (phase 3) on the smoke model to check loss masking and tool-call formatting.
   **Done** (`finetune.py`, `configs/sft-smoke.json`, toy data from `scripts/make_toy_sft.py`).
   After 600 steps (~1 min) on held-out prompts: 100% well-formed and valid tool calls, 92%
   correct tool, 0% exact arguments. On training-set values exact arguments are 71%, so the
   pipeline is sound and the 9M/70-step base model just can't copy unseen values.
3. Real pretraining run and context extension (phase 1).
4. SFT → DPO → Petri evaluation with baselines (phases 3, 4, 6).

## Risks

- **Scale.** 100–300M models often fail to follow a scenario, emit valid tool calls, or stay
  coherent across many turns. The judge may then give low-risk scores because the model is
  incapable, not because it is aligned. Mitigations: train as large as the 9070 XT allows
  (~0.5–1B with more tokens), track capability metrics, and optionally post-train an existing
  small open model in parallel as a control for the post-training pipeline.
- **ROCm + vLLM** support on RDNA4 may lag; the custom Inspect provider is the fallback.
- **API cost** of the auditor and judge: budget per run, and use tags and limits.
- **Petri version drift.** Petri 3.0 changed internal APIs relative to 2.0. Pin the version
  in requirements.
