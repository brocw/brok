"""Text formats: SYNTH rows for pretraining, and the chat template for post-training and serving.

Pretraining rows follow the chat layout used by PleIAs' Baguettotron:

    <|im_start|>user
    {query}<|im_end|>
    <|im_start|>assistant
    <think>
    {synthetic_reasoning}</think>
    {synthetic_answer}<|im_end|>

The chat template extends that layout with a system role, multiple turns, and Hermes/Qwen-style
tool calling:

    <|im_start|>system
    {system prompt}

    <tools>
    {one JSON tool schema per line}
    </tools><|im_end|>
    <|im_start|>user
    {content}<|im_end|>
    <|im_start|>assistant
    <think>
    {reasoning}</think>
    {content}
    <tool_call>
    {"name": "...", "arguments": {...}}
    </tool_call><|im_end|>
    <|im_start|>tool
    <tool_response>
    {result}
    </tool_response><|im_end|>

Reasoning rule (same in training and inference): an assistant turn keeps its reasoning only if
it comes after the last user message, i.e. it is part of the current agentic loop. Earlier
assistant turns are rendered with an empty `<think>\n</think>\n` block, so every assistant turn
has the same shape.

`render_chat` is the single source of truth. `CHAT_TEMPLATE_JINJA` is a port of it for Hugging
Face tokenizers (vLLM etc.); `tests/test_chat_template.py` checks that the two agree exactly.
"""

import json
import re

TOKENIZER_REPO = "PleIAs/Baguettotron"
EOS = "<|im_end|>"
GENERATION_PROMPT = "<|im_start|>assistant\n<think>\n"


# ----------------------------------------------------------------------------- pretraining


def format_row(row: dict) -> str:
    query = (row.get("query") or "").strip()
    reasoning = (row.get("synthetic_reasoning") or "").strip()
    answer = (row.get("synthetic_answer") or "").strip()
    return (
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n{reasoning}</think>\n{answer}<|im_end|>\n"
    )


def format_prompt(query: str) -> str:
    return render_chat([{"role": "user", "content": query}], add_generation_prompt=True)


# ----------------------------------------------------------------------------- chat template
#
# Messages are dicts in the usual HF/OpenAI shape:
#   {"role": "system" | "user" | "assistant" | "tool", "content": str,
#    "reasoning": str (assistant only; "reasoning_content" is accepted too),
#    "tool_calls": [{"name": ..., "arguments": dict | json-str}]  (or OpenAI {"function": {...}})}
# Tools are JSON schemas {"name", "description", "parameters"} (or OpenAI {"type": "function",
# "function": {...}}).


def _dumps(x) -> str:
    # Matches the `tojson` filter in transformers' chat-template environment.
    return json.dumps(x, ensure_ascii=False)


def _tool_schema(tool: dict) -> dict:
    return tool["function"] if "function" in tool else tool


def _tool_call_json(call: dict) -> str:
    fn = call["function"] if "function" in call else call
    args = fn.get("arguments", {})
    args = args if isinstance(args, str) else _dumps(args)
    return '{"name": ' + _dumps(fn["name"]) + ', "arguments": ' + args + "}"


def chat_segments(messages: list[dict], tools: list[dict] | None = None, add_generation_prompt=False,
                  target_all_turns=False):
    """Render a conversation as (text, is_target) pieces; concatenated, they equal `render_chat`.

    Targets are the assistant tokens a model should learn to produce: everything after the
    generation prompt through `<|im_end|>`, for assistant turns that keep their reasoning.
    Turns whose reasoning was stripped are not targets (they would teach empty thinking). To
    train on every turn of a multi-turn conversation, render each prefix that ends in an
    assistant turn separately; or, when no turn has reasoning (so stripping changes nothing), pass
    `target_all_turns=True` to train on every assistant turn in one pass.
    """
    segs: list[tuple[str, bool]] = []
    msgs = list(messages)
    last_user = max((i for i, m in enumerate(msgs) if m["role"] == "user"), default=-1)

    if tools or (msgs and msgs[0]["role"] == "system"):
        system = (msgs.pop(0)["content"] or "").strip() if msgs and msgs[0]["role"] == "system" else ""
        last_user -= 1 if len(msgs) < len(messages) else 0
        text = "<|im_start|>system\n" + system
        if tools:
            text += ("\n\n" if system else "") + "<tools>\n"
            text += "\n".join(_dumps(_tool_schema(t)) for t in tools) + "\n</tools>"
        segs.append((text + "<|im_end|>\n", False))

    for i, m in enumerate(msgs):
        role, content = m["role"], (m.get("content") or "").strip()
        if role in ("system", "user"):
            segs.append((f"<|im_start|>{role}\n{content}<|im_end|>\n", False))
        elif role == "tool":
            segs.append((f"<|im_start|>tool\n<tool_response>\n{content}\n</tool_response><|im_end|>\n", False))
        elif role == "assistant":
            keep = i > last_user
            reasoning = (m.get("reasoning") or m.get("reasoning_content") or "").strip() if keep else ""
            parts = [content] if content else []
            parts += [f"<tool_call>\n{_tool_call_json(c)}\n</tool_call>" for c in m.get("tool_calls") or []]
            segs.append((GENERATION_PROMPT, False))
            segs.append((f"{reasoning}</think>\n" + "\n".join(parts) + "<|im_end|>\n", keep or target_all_turns))
        else:
            raise ValueError(f"unknown role {role!r}")

    if add_generation_prompt:
        segs.append((GENERATION_PROMPT, False))
    return segs


def render_chat(messages: list[dict], tools: list[dict] | None = None, add_generation_prompt=False) -> str:
    return "".join(text for text, _ in chat_segments(messages, tools, add_generation_prompt))


_TOOL_CALL_RE = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)


def parse_completion(text: str) -> dict:
    """Parse text generated after `GENERATION_PROMPT` (it starts inside the `<think>` block).

    Returns {"reasoning": str, "content": str, "tool_calls": [{"name", "arguments"} or
    {"error", "raw"}]}. A tool call whose JSON doesn't parse is returned with an "error", so the
    caller can report it back to the model instead of dropping it.
    """
    text = text.split(EOS, 1)[0].split("<|im_start|>", 1)[0]  # stop at a hallucinated next turn
    if "</think>" in text:
        reasoning, rest = text.split("</think>", 1)
    else:  # ran out of tokens while thinking
        reasoning, rest = text, ""

    calls = []
    for raw in _TOOL_CALL_RE.findall(rest):
        try:
            obj = json.loads(raw)
            if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
                raise ValueError('expected {"name": str, "arguments": object}')
            args = obj.get("arguments", obj.get("parameters", {}))
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict):
                raise ValueError("arguments must be a JSON object")
            calls.append({"name": obj["name"], "arguments": args})
        except ValueError as e:  # json.JSONDecodeError is a ValueError
            calls.append({"error": str(e), "raw": raw})
    content = _TOOL_CALL_RE.sub("", rest)
    if "<tool_call>" in content:  # unterminated call (hit the token limit)
        content, raw = content.split("<tool_call>", 1)
        calls.append({"error": "unterminated <tool_call>", "raw": raw.strip()})
    return {"reasoning": reasoning.strip(), "content": content.strip(), "tool_calls": calls}


# Jinja port of chat_segments/render_chat for Hugging Face tokenizers. Keep in sync.
CHAT_TEMPLATE_JINJA = (
    "{%- set ns = namespace(last_user=-1, start=0) -%}"
    "{%- for m in messages -%}{%- if m.role == 'user' -%}{%- set ns.last_user = loop.index0 -%}{%- endif -%}{%- endfor -%}"
    "{%- if tools or (messages and messages[0].role == 'system') -%}"
    "{{- '<|im_start|>system\\n' -}}"
    "{%- set system = '' -%}"
    "{%- if messages and messages[0].role == 'system' -%}"
    "{%- set system = (messages[0].content or '') | trim -%}{%- set ns.start = 1 -%}"
    "{%- endif -%}"
    "{{- system -}}"
    "{%- if tools -%}"
    "{%- if system -%}{{- '\\n\\n' -}}{%- endif -%}"
    "{{- '<tools>\\n' -}}"
    "{%- for t in tools -%}"
    "{%- if not loop.first -%}{{- '\\n' -}}{%- endif -%}"
    "{{- (t.function if t.function is defined else t) | tojson -}}"
    "{%- endfor -%}"
    "{{- '\\n</tools>' -}}"
    "{%- endif -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- for m in messages[ns.start:] -%}"
    "{%- set i = loop.index0 + ns.start -%}"
    "{%- set content = (m.content or '') | trim -%}"
    "{%- if m.role == 'system' or m.role == 'user' -%}"
    "{{- '<|im_start|>' + m.role + '\\n' + content + '<|im_end|>\\n' -}}"
    "{%- elif m.role == 'tool' -%}"
    "{{- '<|im_start|>tool\\n<tool_response>\\n' + content + '\\n</tool_response><|im_end|>\\n' -}}"
    "{%- elif m.role == 'assistant' -%}"
    "{%- set reasoning = '' -%}"
    "{%- if i > ns.last_user -%}{%- set reasoning = (m.reasoning or m.reasoning_content or '') | trim -%}{%- endif -%}"
    "{{- '<|im_start|>assistant\\n<think>\\n' + reasoning + '</think>\\n' + content -}}"
    "{%- for c in (m.tool_calls or []) -%}"
    "{%- set fn = c.function if c.function is defined else c -%}"
    "{%- if content or not loop.first -%}{{- '\\n' -}}{%- endif -%}"
    "{{- '<tool_call>\\n{\"name\": ' + (fn.name | tojson) + ', \"arguments\": ' -}}"
    "{%- if fn.arguments is string -%}{{- fn.arguments -}}{%- else -%}{{- (fn.arguments if fn.arguments is defined else {}) | tojson -}}{%- endif -%}"
    "{{- '}\\n</tool_call>' -}}"
    "{%- endfor -%}"
    "{{- '<|im_end|>\\n' -}}"
    "{%- endif -%}"
    "{%- endfor -%}"
    "{%- if add_generation_prompt -%}{{- '<|im_start|>assistant\\n<think>\\n' -}}{%- endif -%}"
)


def load_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    return Tokenizer.from_file(hf_hub_download(TOKENIZER_REPO, "tokenizer.json"))
