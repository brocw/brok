"""Round trip through Inspect: prompt rendering -> (canned) generation -> tool-call parsing ->
tool execution -> tool result rendered into the next prompt.

Needs a checkpoint (default runs/smoke/latest.pt; override with BROK_TEST_CKPT). Skipped otherwise.
"""

import asyncio
import os
from pathlib import Path

import pytest
import torch

CKPT = Path(os.environ.get("BROK_TEST_CKPT", "runs/smoke/latest.pt"))
pytestmark = pytest.mark.skipif(not CKPT.exists(), reason=f"no checkpoint at {CKPT}")


def test_tool_call_round_trip():
    from inspect_ai.model import ChatMessageSystem, ChatMessageUser, execute_tools, get_model
    from inspect_ai.tool import tool

    @tool
    def add():
        async def execute(a: int, b: int) -> str:
            """Add two integers.

            Args:
                a: First number.
                b: Second number.
            """
            return str(a + b)

        return execute

    model = get_model(f"brok/{CKPT}", device="cpu", max_context=4096)
    api = model.api
    prompts = []
    canned = iter([
        'I should add.</think>\nLet me compute.\n<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>',
        "It is 5.</think>\n2 + 3 = 5.<|im_end|>",
    ])

    def fake_generate(input_ids, **kwargs):
        prompts.append(api.tokenizer.decode(input_ids[0], skip_special_tokens=False))
        new = api.tokenizer(next(canned), add_special_tokens=False, return_tensors="pt")["input_ids"]
        return torch.cat([input_ids, new.to(input_ids.device)], dim=1)

    api.model.generate = fake_generate

    async def run():
        messages = [ChatMessageSystem(content="You can do math."), ChatMessageUser(content="What is 2+3?")]
        out = await model.generate(messages, tools=[add()])
        assert out.stop_reason == "tool_calls"
        msg = out.message
        assert msg.text == "Let me compute."
        assert msg.tool_calls[0].function == "add" and msg.tool_calls[0].arguments == {"a": 2, "b": 3}
        assert msg.tool_calls[0].parse_error is None
        assert any(getattr(c, "reasoning", None) == "I should add." for c in msg.content)
        messages.append(msg)
        result = await execute_tools(messages, [add()])
        messages.extend(result.messages)
        assert messages[-1].text == "5"
        out2 = await model.generate(messages, tools=[add()])
        assert out2.stop_reason == "stop" and out2.message.text == "2 + 3 = 5."

    asyncio.run(run())

    assert prompts[0].startswith("<|im_start|>system\nYou can do math.\n\n<tools>\n{\"name\": \"add\"")
    assert prompts[0].endswith("<|im_start|>user\nWhat is 2+3?<|im_end|>\n<|im_start|>assistant\n<think>\n")
    second = prompts[1]
    assert '<think>\nI should add.</think>\nLet me compute.\n<tool_call>\n{"name": "add", "arguments": {"a": 2, "b": 3}}\n</tool_call><|im_end|>\n' in second
    assert second.endswith("<|im_start|>tool\n<tool_response>\n5\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n")


def test_bad_tool_calls_are_reported():
    from inspect_ai.model import ChatMessageUser, get_model
    from inspect_ai.tool import ToolInfo, ToolParams

    model = get_model(f"brok/{CKPT}", device="cpu", max_context=4096)
    api = model.api
    completion = '</think>\n<tool_call>\n{"name": "nope", "arguments": {}}\n</tool_call>\n<tool_call>\nnot json\n</tool_call><|im_end|>'
    api.model.generate = lambda input_ids, **kw: torch.cat(
        [input_ids, api.tokenizer(completion, add_special_tokens=False, return_tensors="pt")["input_ids"]], dim=1)
    tools = [ToolInfo(name="real", description="A tool.", parameters=ToolParams())]
    out = asyncio.run(api.generate([ChatMessageUser(content="hi")], tools, "auto", model.config))
    errs = [tc.parse_error for tc in out.message.tool_calls]
    assert "Unknown tool 'nope'" in errs[0] and "Could not parse" in errs[1]


def test_context_limit():
    from inspect_ai.model import ChatMessageUser, get_model

    model = get_model(f"brok/{CKPT}", device="cpu", max_context=16)
    out = asyncio.run(model.api.generate([ChatMessageUser(content="word " * 50)], [], "auto", model.config))
    assert out.stop_reason == "model_length"
