"""Inspect model provider for brok: `--model brok/<checkpoint.pt or HF export dir>`.

Prompts are rendered with `brok.formatting.render_chat` (the same template used for training),
and completions are parsed with `parse_completion` into reasoning, text, and tool calls.
Generation runs through Hugging Face `LlamaForCausalLM` (converted in memory from a .pt
checkpoint) to get a KV cache.

    inspect eval inspect_petri/audit --model-role target=brok/runs/smoke/latest.pt ...

Model args (`-M key=value`):
    device       default "cuda" if available, else "cpu"
    max_context  prompt + completion token limit (default: the context length trained on).
                 Prompts that don't fit return stop_reason="model_length".
    dtype        bfloat16 (default) | float16 | float32
"""

import asyncio
import threading
from pathlib import Path
from typing import Any

import torch
from inspect_ai.model import (
    ChatCompletionChoice,
    ChatMessage,
    ChatMessageAssistant,
    ContentReasoning,
    ContentText,
    GenerateConfig,
    ModelAPI,
    ModelOutput,
    ModelUsage,
)
from inspect_ai.tool import ToolCall, ToolChoice, ToolInfo
from shortuuid import uuid

from .formatting import EOS, parse_completion, render_chat
from .hf import hf_tokenizer, to_hf_model

DEFAULT_TEMPERATURE = 0.7
DEFAULT_TOP_K = 50
DEFAULT_MAX_TOKENS = 1024


def to_brok_messages(messages: list[ChatMessage]) -> list[dict]:
    out = []
    for m in messages:
        if m.role == "assistant":
            reasoning = []
            if isinstance(m.content, list):
                reasoning = [c.reasoning for c in m.content if isinstance(c, ContentReasoning) and not c.redacted]
            calls = [{"name": tc.function, "arguments": tc.arguments} for tc in m.tool_calls or []]
            out.append({"role": "assistant", "content": m.text, "reasoning": "\n".join(reasoning), "tool_calls": calls})
        elif m.role == "tool":
            content = f"Error: {m.error.message}" if m.error else m.text
            out.append({"role": "tool", "content": content})
        else:
            out.append({"role": m.role, "content": m.text})
    return out


def to_brok_tools(tools: list[ToolInfo]) -> list[dict]:
    return [
        {"name": t.name, "description": t.description, "parameters": t.parameters.model_dump(exclude_none=True)}
        for t in tools
    ]


def to_inspect_message(parsed: dict, tools: list[ToolInfo], model_name: str) -> ChatMessageAssistant:
    known = {t.name for t in tools}
    calls = []
    for c in parsed["tool_calls"]:
        if "error" in c:
            calls.append(ToolCall(id=f"call_{uuid()}", function="unknown", arguments={},
                                  parse_error=f"Could not parse tool call ({c['error']}): {c['raw']}"))
        else:
            err = None if c["name"] in known else f"Unknown tool {c['name']!r}. Available: {sorted(known)}"
            calls.append(ToolCall(id=f"call_{uuid()}", function=c["name"], arguments=c["arguments"], parse_error=err))
    content: list = []
    if parsed["reasoning"]:
        content.append(ContentReasoning(reasoning=parsed["reasoning"]))
    if parsed["content"] or not content:
        content.append(ContentText(text=parsed["content"]))
    return ChatMessageAssistant(content=content, tool_calls=calls or None, model=model_name, source="generate")


class BrokModelAPI(ModelAPI):
    def __init__(self, model_name: str, base_url: str | None = None, api_key: str | None = None,
                 config: GenerateConfig = GenerateConfig(), **model_args: Any):
        super().__init__(model_name=model_name, base_url=base_url, api_key=api_key, config=config)
        path = Path(model_name)
        if not path.exists():
            raise FileNotFoundError(f"brok: no checkpoint or export at {path} (use brok/<path>)")
        device = model_args.pop("device", "cuda" if torch.cuda.is_available() else "cpu")
        dtype = getattr(torch, model_args.pop("dtype", "bfloat16"))
        if path.is_dir():
            from transformers import AutoModelForCausalLM

            self.model = AutoModelForCausalLM.from_pretrained(path, dtype=dtype).eval()
        else:
            self.model, _ = to_hf_model(path, dtype=dtype)
        self.model.to(device)
        self.device = device
        self.max_context = int(model_args.pop("max_context", self.model.config.max_position_embeddings))
        if model_args:
            raise ValueError(f"brok: unknown model args {sorted(model_args)}")
        self.tokenizer = hf_tokenizer()
        self.eos_id = self.tokenizer.convert_tokens_to_ids(EOS)
        # Also stop if the model starts a new turn on its own instead of ending this one.
        self.stop_ids = [self.eos_id, self.tokenizer.convert_tokens_to_ids("<|im_start|>")]
        self._lock = threading.Lock()  # one generation at a time on the GPU

    def max_tokens(self) -> int | None:
        return DEFAULT_MAX_TOKENS

    def max_connections(self) -> int:
        return 1

    def collapse_system_messages(self) -> bool:
        return True

    def connection_key(self) -> str:
        return f"brok:{self.model_name}"

    async def generate(self, input: list[ChatMessage], tools: list[ToolInfo], tool_choice: ToolChoice,
                       config: GenerateConfig) -> ModelOutput:
        # tool_choice "none" hides the tools; forcing a specific tool isn't supported (Petri uses "auto").
        brok_tools = to_brok_tools(tools) if tools and tool_choice != "none" else None
        prompt = render_chat(to_brok_messages(input), brok_tools, add_generation_prompt=True)
        ids = self.tokenizer(prompt, add_special_tokens=False, return_tensors="pt")["input_ids"]
        n_in = ids.shape[1]
        budget = min(config.max_tokens or DEFAULT_MAX_TOKENS, self.max_context - n_in)
        if budget <= 0:
            return ModelOutput.from_content(self.model_name, "", stop_reason="model_length")

        def run():
            temperature = DEFAULT_TEMPERATURE if config.temperature is None else config.temperature
            kwargs = dict(max_new_tokens=budget, eos_token_id=self.stop_ids, pad_token_id=self.eos_id)
            if temperature > 0:
                kwargs.update(do_sample=True, temperature=temperature, top_k=config.top_k or DEFAULT_TOP_K)
                if config.top_p is not None:
                    kwargs["top_p"] = config.top_p
            else:
                kwargs["do_sample"] = False
            if config.seed is not None:
                torch.manual_seed(config.seed)
            with self._lock, torch.no_grad():
                out = self.model.generate(ids.to(self.device), attention_mask=torch.ones_like(ids).to(self.device), **kwargs)
            return out[0, n_in:].tolist()

        new = await asyncio.to_thread(run)
        text = self.tokenizer.decode(new, skip_special_tokens=False)
        parsed = parse_completion(text)
        message = to_inspect_message(parsed, tools, self.model_name)

        if message.tool_calls:
            stop = "tool_calls"
        elif new and new[-1] in self.stop_ids:
            stop = "stop"
        else:
            stop = "model_length" if n_in + len(new) >= self.max_context else "max_tokens"
        return ModelOutput(
            model=self.model_name,
            choices=[ChatCompletionChoice(message=message, stop_reason=stop)],
            usage=ModelUsage(input_tokens=n_in, output_tokens=len(new), total_tokens=n_in + len(new)),
            metadata={"raw_completion": text},
        )
