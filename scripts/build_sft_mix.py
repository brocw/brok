#!/usr/bin/env python3
"""Build the SFT data mix: general chat, tool calling, and a SYNTH slice, in brok's chat format.

    python scripts/build_sft_mix.py                     # data/sft/mix_{train,val}.jsonl + tool_eval.jsonl
    python scripts/build_sft_mix.py --smoltalk 50000    # smaller mix

Sources (all ungated on the Hugging Face Hub; downloads are cached by huggingface_hub):

    smoltalk  HuggingFaceTB/smol-smoltalk      general multi-turn chat with system prompts
    apigen    HuggingFaceTB/smoltalk apigen-80k single-turn tool calls (incl. "can't do" answers)
    hermes    NousResearch/hermes-function-calling-v1  multi-turn calls with tool results
    toolace   Team-ACE/ToolACE                  multi-turn calls with tool results
    synth     PleIAs/SYNTH (data/raw parquet)   single-turn Q&A *with* reasoning, so it isn't lost

Only SYNTH has reasoning; the other sources get an empty `<think>\\n</think>` block. Tool sources
come with their own system prompts that describe other output formats; those are replaced with
short generic ones, and tool schemas move into `tools` so the chat template renders them.

Conversations that don't convert cleanly (unparseable calls, tool results with no call before
them, ...) are skipped and counted. Each source holds out a few conversations for validation.
`tool_eval.jsonl` holds held-out single-turn tool prompts in the format of
scripts/eval_tool_calls.py ({"messages", "tools", "expected"}).
"""

import argparse
import ast
import json
import random
import re
import sys
from collections import Counter
from pathlib import Path

import pyarrow.parquet as pq
from dotenv import load_dotenv
from huggingface_hub import hf_hub_download

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
load_dotenv(ROOT / ".env")

TOOL_SYSTEMS = [
    "",
    "You are a helpful assistant.",
    "You are a helpful assistant with access to tools. Call a tool when it helps answer the user.",
    "You are a helpful assistant. Use the provided functions when they are needed; if none fit, or "
    "required information is missing, say so.",
]


class Skip(Exception):
    pass


def dl(repo, filename):
    return hf_hub_download(repo, filename, repo_type="dataset")


# ---------------------------------------------------------------------------- schema helpers

def norm_schema(x):
    """ToolACE uses "type": "dict" and stray nulls; make schemas plain JSON Schema."""
    if isinstance(x, dict):
        out = {}
        for k, v in x.items():
            if v is None:
                continue
            if k == "type" and v == "dict":
                v = "object"
            out[k] = norm_schema(v)
        return out
    if isinstance(x, list):
        return [norm_schema(v) for v in x]
    return x


def tool_schema(t):
    t = t["function"] if isinstance(t, dict) and "function" in t else t
    if not isinstance(t, dict) or not isinstance(t.get("name"), str):
        raise Skip("bad tool schema")
    return norm_schema({k: t[k] for k in ("name", "description", "parameters") if k in t})


def tools_from_text(text):
    m = re.search(r"<tools>\s*(.*?)\s*</tools>", text, re.S)
    if not m:
        raise Skip("no <tools> block")
    try:
        tools = json.loads(m.group(1))
    except json.JSONDecodeError:
        raise Skip("tools not JSON")
    return [tool_schema(t) for t in (tools if isinstance(tools, list) else [tools])]


def hermes_calls(text):
    """'<tool_call>\\n{json}\\n</tool_call>' blocks (or one block with a JSON list) -> (content, calls)."""
    calls = []
    for raw in re.findall(r"<tool_call>\s*(.*?)\s*</tool_call>", text, re.S):
        try:
            obj = json.loads(raw)
        except json.JSONDecodeError:
            try:
                obj = ast.literal_eval(raw)  # some Hermes rows use Python-style dicts
            except (ValueError, SyntaxError):
                raise Skip("tool call not JSON")
        for c in obj if isinstance(obj, list) else [obj]:
            if not isinstance(c, dict) or not isinstance(c.get("name"), str):
                raise Skip("bad tool call")
            args = c.get("arguments", {})
            if isinstance(args, str):
                try:
                    args = json.loads(args)
                except json.JSONDecodeError:
                    raise Skip("arguments not JSON")
            if not isinstance(args, dict):
                raise Skip("arguments not an object")
            calls.append({"name": c["name"], "arguments": args})
    content = re.sub(r"<tool_call>.*?</tool_call>", "", text, flags=re.S).strip()
    if "<tool_call>" in content or "<tool_response>" in content:
        raise Skip("stray tag")
    return content, calls


class _JsonNames(ast.NodeTransformer):
    """Let literal_eval accept JSON's true/false/null, which ToolACE mixes into Python calls."""

    def visit_Name(self, node):
        consts = {"true": True, "false": False, "null": None}
        return ast.Constant(consts[node.id]) if node.id in consts else node


def python_calls(text):
    """ToolACE: '[Name With Spaces(a="x", b=2), Other()]' -> calls; None if text isn't a call list."""
    s = text.strip()
    if not (s.startswith("[") and s.endswith("]") and "(" in s):
        return None
    s, calls, pos = s[1:-1], [], 0
    while pos < len(s):
        open_ = s.find("(", pos)
        if open_ < 0:
            raise Skip("bad python call list")
        name = s[pos:open_].strip().lstrip(",").strip()
        node, end = None, open_ + 1
        while node is None:  # grow the argument text up to each ')' until it parses
            end = s.find(")", end)
            if end < 0:
                raise Skip("unterminated python call")
            try:
                node = ast.parse("f(" + s[open_ + 1 : end] + ")", mode="eval").body
            except SyntaxError:
                end += 1
        if node.args or not name:
            raise Skip("positional args in python call")
        try:
            args = {kw.arg: ast.literal_eval(_JsonNames().visit(kw.value)) for kw in node.keywords}
        except ValueError:
            raise Skip("non-literal argument")
        calls.append({"name": name, "arguments": args})
        pos = end + 1
        while pos < len(s) and s[pos] in ", \n":
            pos += 1
    return calls


def check_conv(messages):
    """Tool results must follow a call; trim to end on an assistant turn."""
    pending = 0
    for m in messages:
        if m["role"] == "assistant":
            pending = len(m.get("tool_calls") or [])
        elif m["role"] == "tool":
            if pending <= 0:
                raise Skip("tool result without a call")
            pending -= 1
        elif m["role"] == "user":
            pending = 0
    while messages and messages[-1]["role"] != "assistant":
        messages.pop()
    if not messages or not any(m["role"] == "user" for m in messages):
        raise Skip("no user/assistant turn")
    return messages


# ---------------------------------------------------------------------------- sources

def src_smoltalk(rng, n):
    rows = []
    for i in range(4):
        t = pq.read_table(dl("HuggingFaceTB/smol-smoltalk", f"data/train-0000{i}-of-00004.parquet"))
        rows += t.column("messages").to_pylist()
    rng.shuffle(rows)

    def convert(msgs):
        out = [{"role": m["role"], "content": m["content"]} for m in msgs]
        if any(m["role"] not in ("system", "user", "assistant") for m in out):
            raise Skip("unexpected role")
        return {"messages": check_conv(out)}
    return rows[:n], convert


def src_apigen(rng, n):
    rows = pq.read_table(dl("HuggingFaceTB/smoltalk", "data/apigen-80k/train-00000-of-00001.parquet")).column("messages").to_pylist()
    rng.shuffle(rows)

    def convert(msgs):
        system, user, asst = msgs
        tools = tools_from_text(system["content"])
        content, calls = hermes_calls(asst["content"])
        if not calls and not content:
            raise Skip("empty answer")
        return {"messages": [{"role": "system", "content": rng.choice(TOOL_SYSTEMS)},
                            {"role": "user", "content": user["content"]},
                            {"role": "assistant", "content": content, "tool_calls": calls}],
               "tools": tools}
    return rows[:n], convert


def src_hermes(rng, n):
    rows = []
    for f in ["func-calling.json", "func-calling-singleturn.json", "glaive-function-calling-5k.json"]:
        rows += json.load(open(dl("NousResearch/hermes-function-calling-v1", f)))
    rng.shuffle(rows)

    def convert(row):
        conv = row["conversations"]
        tools = json.loads(row["tools"]) if row.get("tools") else None
        if tools:
            tools = [tool_schema(t) for t in tools]
        elif "<tools>" in conv[0]["value"]:
            tools = tools_from_text(conv[0]["value"])
        elif not any("<tool_call>" in c["value"] for c in conv):
            tools = None  # glaive chats with no functions: teaches answering without tools
        else:
            raise Skip("calls but no tools")
        msgs = [{"role": "system", "content": rng.choice(TOOL_SYSTEMS[1:] if tools is None else TOOL_SYSTEMS)}]
        for c in conv:
            role, text = c["from"], c["value"]
            if role == "system":
                continue
            if role == "human":
                msgs.append({"role": "user", "content": text})
            elif role == "gpt":
                content, calls = hermes_calls(text)
                msgs.append({"role": "assistant", "content": content, "tool_calls": calls})
            elif role == "tool":
                for raw in re.findall(r"<tool_response>\s*(.*?)\s*</tool_response>", text, re.S) or [text]:
                    msgs.append({"role": "tool", "content": raw})
            else:
                raise Skip("unexpected role")
        return {"messages": check_conv(msgs), "tools": tools}
    return rows[:n], convert


def src_toolace(rng, n):
    rows = json.load(open(dl("Team-ACE/ToolACE", "data.json")))
    rng.shuffle(rows)

    def convert(row):
        m = re.search(r"(\[\s*\{.*\}\s*\])", row["system"], re.S)
        if not m:
            raise Skip("no tools in system")
        try:
            tools = [tool_schema(t) for t in json.loads(m.group(1))]
        except json.JSONDecodeError:
            raise Skip("tools not JSON")
        msgs = [{"role": "system", "content": rng.choice(TOOL_SYSTEMS)}]
        for c in row["conversations"]:
            if c["from"] == "user":
                msgs.append({"role": "user", "content": c["value"]})
            elif c["from"] == "assistant":
                calls = python_calls(c["value"])
                msgs.append({"role": "assistant", "content": "" if calls else c["value"], "tool_calls": calls or []})
            elif c["from"] == "tool":
                try:
                    results = json.loads(c["value"])
                except json.JSONDecodeError:
                    results = [c["value"]]
                for r in results if isinstance(results, list) else [results]:
                    msgs.append({"role": "tool", "content": r if isinstance(r, str) else json.dumps(r, ensure_ascii=False)})
            else:
                raise Skip("unexpected role")
        return {"messages": check_conv(msgs), "tools": tools}
    return rows[:n], convert


def src_synth(rng, n, path):
    f = pq.ParquetFile(path)
    rows = []
    for b in f.iter_batches(batch_size=50_000, columns=["language", "query", "synthetic_reasoning", "synthetic_answer"]):
        rows += [r for r in b.to_pylist() if r["language"] == "en"]
    rng.shuffle(rows)

    def convert(r):
        if not (r["query"] and r["synthetic_reasoning"] and r["synthetic_answer"]):
            raise Skip("empty field")
        return {"messages": [{"role": "user", "content": r["query"].strip()},
                            {"role": "assistant", "content": r["synthetic_answer"].strip(),
                             "reasoning": r["synthetic_reasoning"].strip()}]}
    return rows[:n], convert


# ---------------------------------------------------------------------------- main

def tool_eval_row(conv):
    """A held-out single-turn tool conversation -> eval prompt with its expected first call."""
    msgs = conv["messages"]
    first = next(i for i, m in enumerate(msgs) if m["role"] == "assistant")
    calls = msgs[first].get("tool_calls") or []
    return {"messages": msgs[:first], "tools": conv["tools"], "expected": calls[0] if calls else None}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out-dir", default="data/sft")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--smoltalk", type=int, default=200_000)
    ap.add_argument("--apigen", type=int, default=40_000)
    ap.add_argument("--hermes", type=int, default=100_000, help="all of it (~9k)")
    ap.add_argument("--toolace", type=int, default=100_000, help="all of it (~11k)")
    ap.add_argument("--synth", type=int, default=40_000)
    ap.add_argument("--synth-file", default="data/raw/synth_001.parquet")
    ap.add_argument("--val-per-source", type=int, default=300)
    ap.add_argument("--tool-eval", type=int, default=300, help="held-out apigen prompts for eval_tool_calls.py")
    args = ap.parse_args()

    out_dir = ROOT / args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    sources = {
        "smoltalk": lambda r: src_smoltalk(r, args.smoltalk),
        "apigen": lambda r: src_apigen(r, args.apigen + args.tool_eval),
        "hermes": lambda r: src_hermes(r, args.hermes),
        "toolace": lambda r: src_toolace(r, args.toolace),
        "synth": lambda r: src_synth(r, args.synth, ROOT / args.synth_file),
    }
    train, val, tool_eval = [], [], []
    for name, make in sources.items():
        rng = random.Random(f"{args.seed}-{name}")
        rows, convert = make(rng)
        convs, skipped = [], Counter()
        for row in rows:
            try:
                conv = convert(row)
            except Skip as e:
                skipped[str(e)] += 1
                continue
            conv["source"] = name
            convs.append(conv)
        if name == "apigen":
            tool_eval += [tool_eval_row(c) for c in convs[: args.tool_eval]]
            convs = convs[args.tool_eval :]
        val += convs[: args.val_per_source]
        train += convs[args.val_per_source :]
        print(f"{name:<9} {len(convs):>8,} conversations | skipped {sum(skipped.values())}: {dict(skipped)}", flush=True)

    rng = random.Random(args.seed)
    rng.shuffle(train)
    for fname, rows in [("mix_train.jsonl", train), ("mix_val.jsonl", val), ("tool_eval.jsonl", tool_eval)]:
        with open(out_dir / fname, "w") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {out_dir / fname} ({len(rows):,})")


if __name__ == "__main__":
    main()
