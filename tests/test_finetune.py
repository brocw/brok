"""Loss masking: the tokens with labels decode to exactly the assistant targets."""

import numpy as np

from brok.formatting import load_tokenizer
from finetune import IGNORE, SFTSampler, split_turns, tokenize

CONV = {
    "tools": [{"name": "add", "description": "Add.", "parameters": {"type": "object", "properties": {}}}],
    "messages": [
        {"role": "system", "content": "S"},
        {"role": "user", "content": "1+2?"},
        {"role": "assistant", "content": "", "reasoning": "use add", "tool_calls": [{"name": "add", "arguments": {"a": 1, "b": 2}}]},
        {"role": "tool", "content": "3"},
        {"role": "assistant", "content": "3.", "reasoning": "done"},
        {"role": "user", "content": "thanks"},
        {"role": "assistant", "content": "welcome", "reasoning": "polite"},
    ],
}


def test_split_turns():
    ex = split_turns(CONV)
    assert [len(e["messages"]) for e in ex] == [5, 7]


def test_masking():
    tok = load_tokenizer()
    first, second = split_turns(CONV)
    ids, labels = tokenize(first, tok)
    assert len(ids) == len(labels)
    kept = labels[labels != IGNORE]
    text = tok.decode(kept.tolist(), skip_special_tokens=False)
    assert text == (
        'use add</think>\n<tool_call>\n{"name": "add", "arguments": {"a": 1, "b": 2}}\n</tool_call><|im_end|>\n'
        "done</think>\n3.<|im_end|>\n"
    )
    ids, labels = tokenize(second, tok)
    text = tok.decode(labels[labels != IGNORE].tolist(), skip_special_tokens=False)
    assert text == "polite</think>\nwelcome<|im_end|>\n"  # earlier turns are context only here

    # Batching shifts labels by one and pads with IGNORE.
    x, y = SFTSampler([tokenize(first, tok), tokenize(second, tok)], pad_id=0, seed=0).batch(0, 0, indices=[0, 1])
    assert x.shape == y.shape
    i0, l0 = tokenize(first, tok)
    assert (x[0, : len(i0) - 1].numpy() == i0[:-1]).all() and (y[0, : len(l0) - 1].numpy() == l0[1:]).all()
    assert (y[1, len(tokenize(second, tok)[0]) - 1 :] == IGNORE).all()
    assert np.isin(y.numpy(), [IGNORE]).sum() > 0
