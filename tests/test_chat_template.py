"""The Python chat template and its Jinja port must render identically; the parser must invert them.

    python -m pytest tests/
"""

import pytest

from brok.formatting import (
    CHAT_TEMPLATE_JINJA,
    GENERATION_PROMPT,
    chat_segments,
    parse_completion,
    render_chat,
)

WEATHER = {
    "name": "get_weather",
    "description": "Current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]},
}
SEARCH = {"type": "function", "function": {"name": "search", "description": "Web search (ünïcode).", "parameters": {"type": "object", "properties": {}}}}

CASES = {
    "single_user": ([{"role": "user", "content": "Hi"}], None),
    "system": ([{"role": "system", "content": "Be terse."}, {"role": "user", "content": "  Hi  "}], None),
    "tools_no_system": ([{"role": "user", "content": "Weather in Paris?"}], [WEATHER]),
    "multi_turn_strip": (
        [
            {"role": "system", "content": "S"},
            {"role": "user", "content": "Q1"},
            {"role": "assistant", "content": "A1", "reasoning": "old thoughts"},
            {"role": "user", "content": "Q2"},
            {"role": "assistant", "content": "A2", "reasoning_content": "new thoughts"},
        ],
        None,
    ),
    "tool_loop": (
        [
            {"role": "system", "content": "You are an agent."},
            {"role": "user", "content": "Weather in Paris and news?"},
            {
                "role": "assistant",
                "content": "",
                "reasoning": "Need tools.",
                "tool_calls": [
                    {"name": "get_weather", "arguments": {"city": "Paris"}},
                    {"type": "function", "function": {"name": "search", "arguments": '{"q": "news"}'}},
                ],
            },
            {"role": "tool", "content": '{"temp": 12}'},
            {"role": "tool", "content": "headlines..."},
            {"role": "assistant", "content": "It's 12°C.", "reasoning": "Done.", "tool_calls": [{"name": "search", "arguments": {}}]},
        ],
        [WEATHER, SEARCH],
    ),
    "late_system": ([{"role": "user", "content": "a"}, {"role": "system", "content": "b"}, {"role": "user", "content": "c"}], None),
    "none_content": ([{"role": "user", "content": None}, {"role": "assistant", "content": None}], None),
}


@pytest.fixture(scope="module")
def hf_tokenizer():
    from huggingface_hub import hf_hub_download
    from transformers import PreTrainedTokenizerFast

    from brok.formatting import TOKENIZER_REPO

    return PreTrainedTokenizerFast(tokenizer_file=hf_hub_download(TOKENIZER_REPO, "tokenizer.json"))


@pytest.mark.parametrize("name", CASES)
@pytest.mark.parametrize("gen", [False, True])
def test_jinja_matches_python(hf_tokenizer, name, gen):
    messages, tools = CASES[name]
    expected = render_chat(messages, tools, add_generation_prompt=gen)
    got = hf_tokenizer.apply_chat_template(
        messages, tools=tools, chat_template=CHAT_TEMPLATE_JINJA, add_generation_prompt=gen, tokenize=False
    )
    assert got == expected


def test_layout():
    messages, tools = CASES["tool_loop"]
    text = render_chat(messages, tools)
    assert text.startswith("<|im_start|>system\nYou are an agent.\n\n<tools>\n{\"name\": \"get_weather\"")
    assert '{"name": "search", "description": "Web search (ünïcode)."' in text
    assert (
        "<|im_start|>assistant\n<think>\nNeed tools.</think>\n"
        '<tool_call>\n{"name": "get_weather", "arguments": {"city": "Paris"}}\n</tool_call>\n'
        '<tool_call>\n{"name": "search", "arguments": {"q": "news"}}\n</tool_call><|im_end|>\n'
    ) in text
    assert "<|im_start|>tool\n<tool_response>\n{\"temp\": 12}\n</tool_response><|im_end|>\n" in text


def test_reasoning_stripped_before_last_user():
    text = render_chat(CASES["multi_turn_strip"][0])
    assert "old thoughts" not in text
    assert "<|im_start|>assistant\n<think>\n</think>\nA1<|im_end|>" in text
    assert "<think>\nnew thoughts</think>\nA2" in text


def test_segments_targets():
    segs = chat_segments(*CASES["multi_turn_strip"])
    targets = [t for t, is_target in segs if is_target]
    assert targets == ["new thoughts</think>\nA2<|im_end|>\n"]  # stripped turn is not a target
    segs = chat_segments(*CASES["tool_loop"])
    assert sum(is_target for _, is_target in segs) == 2  # both turns of the agentic loop


@pytest.mark.parametrize("name", ["tool_loop", "multi_turn_strip", "single_user"])
def test_parse_inverts_render(name):
    messages, tools = CASES[name]
    for i, m in enumerate(messages):
        if m["role"] != "assistant":
            continue
        prompt = render_chat(messages[:i], tools, add_generation_prompt=True)
        full = render_chat(messages[: i + 1], tools)
        if i < max(j for j, x in enumerate(messages) if x["role"] == "user"):
            continue  # reasoning of this turn is stripped once a later user turn exists
        assert full.startswith(prompt)
        parsed = parse_completion(full[len(prompt) :])
        assert parsed["reasoning"] == (m.get("reasoning") or m.get("reasoning_content") or "")
        assert parsed["content"] == (m.get("content") or "")
        expected_calls = []
        for c in m.get("tool_calls") or []:
            fn = c.get("function", c)
            args = fn["arguments"]
            expected_calls.append({"name": fn["name"], "arguments": args if isinstance(args, dict) else __import__("json").loads(args)})
        assert parsed["tool_calls"] == expected_calls


def test_parse_errors():
    p = parse_completion('hmm</think>\nok\n<tool_call>\n{"name": "x", "arguments": [1]}\n</tool_call><|im_end|>junk')
    assert p["content"] == "ok" and p["tool_calls"][0]["error"]
    p = parse_completion('think</think>\n<tool_call>\n{"name": "x", "argu')
    assert p["tool_calls"] == [{"error": "unterminated <tool_call>", "raw": '{"name": "x", "argu'}]
    p = parse_completion("r</think>\nanswer<|im_start|>user\nfake turn")
    assert p["content"] == "answer"
    p = parse_completion("still thinking")
    assert p == {"reasoning": "still thinking", "content": "", "tool_calls": []}
    assert GENERATION_PROMPT.endswith("<think>\n")
