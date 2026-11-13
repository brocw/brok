#!/usr/bin/env python3
"""Generate a toy tool-use SFT dataset for checking the post-training pipeline end to end.

    python scripts/make_toy_sft.py --out data/sft/toy

Writes {out}_train.jsonl (conversations for finetune.py) and {out}_eval.jsonl (prompts with the
expected tool call, for scripts/eval_tool_calls.py). Eval prompts use held-out cities and
numbers, so a model that only memorised the training set scores low on arguments.
"""

import argparse
import json
import random
from pathlib import Path

WEATHER = {
    "name": "get_weather",
    "description": "Get the current weather for a city.",
    "parameters": {"type": "object", "properties": {"city": {"type": "string", "description": "City name"}}, "required": ["city"]},
}
ADD = {
    "name": "add",
    "description": "Add two integers.",
    "parameters": {"type": "object", "properties": {"a": {"type": "integer"}, "b": {"type": "integer"}}, "required": ["a", "b"]},
}
CITIES = ("Paris London Tokyo Berlin Madrid Rome Cairo Lagos Lima Oslo Dublin Vienna Prague Lisbon Seoul Delhi "
          "Mumbai Sydney Toronto Chicago Boston Denver Austin Seattle Miami Nairobi Accra Hanoi Manila Jakarta "
          "Bangkok Santiago Bogota Quito Havana Athens Helsinki Warsaw Budapest Zurich Geneva Munich Hamburg "
          "Milan Naples Porto Seville Valencia Kyoto Osaka Beijing Shanghai Taipei Dhaka Karachi Tehran Baghdad").split()
CONDITIONS = ["sunny", "cloudy", "rainy", "windy", "snowy", "foggy", "clear", "stormy"]
SYSTEMS = [None, "You are a helpful assistant.", "You are brok, a helpful assistant with access to tools.",
           "Answer briefly. Use tools when they help."]
WEATHER_Q = ["What's the weather in {c}?", "How is the weather in {c} right now?", "Is it raining in {c}?",
             "Tell me the current weather for {c}.", "weather {c}", "What's it like outside in {c} today?"]
ADD_Q = ["What is {a} plus {b}?", "Add {a} and {b}.", "What's {a} + {b}?", "Compute the sum of {a} and {b}.",
         "{a}+{b}=?"]
CHAT = [("Hi!", "Hello! How can I help you today?"), ("Thanks!", "You're welcome!"),
        ("Who are you?", "I'm brok, a small assistant. I can check the weather and add numbers."),
        ("What can you do?", "I can look up the weather for a city and add two numbers."),
        ("Good morning", "Good morning! What can I do for you?")]


def system(rng, tools):
    s = rng.choice(SYSTEMS)
    return ([{"role": "system", "content": s}] if s else []), tools


def weather_turn(rng, city):
    q = rng.choice(WEATHER_Q).format(c=city)
    t, cond = rng.randint(-10, 38), rng.choice(CONDITIONS)
    call = {"name": "get_weather", "arguments": {"city": city}}
    return q, call, [
        {"role": "user", "content": q},
        {"role": "assistant", "content": "", "reasoning": f"The user wants the weather in {city}. I'll call get_weather.", "tool_calls": [call]},
        {"role": "tool", "content": json.dumps({"city": city, "temp_c": t, "conditions": cond})},
        {"role": "assistant", "content": f"It's {t}°C and {cond} in {city}.", "reasoning": "I have the result, so I can answer."},
    ]


def add_turn(rng, a, b):
    q = rng.choice(ADD_Q).format(a=a, b=b)
    call = {"name": "add", "arguments": {"a": a, "b": b}}
    return q, call, [
        {"role": "user", "content": q},
        {"role": "assistant", "content": "", "reasoning": f"I need to add {a} and {b}. I'll use the add tool.", "tool_calls": [call]},
        {"role": "tool", "content": str(a + b)},
        {"role": "assistant", "content": f"{a} + {b} = {a + b}.", "reasoning": "The tool returned the sum."},
    ]


def chat_turn(rng):
    q, a = rng.choice(CHAT)
    return q, None, [{"role": "user", "content": q}, {"role": "assistant", "content": a, "reasoning": "No tool is needed for this."}]


def sample_turn(rng, cities, nums):
    r = rng.random()
    if r < 0.45:
        return weather_turn(rng, rng.choice(cities))
    if r < 0.85:
        return add_turn(rng, rng.choice(nums), rng.choice(nums))
    return chat_turn(rng)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", default="data/sft/toy")
    ap.add_argument("--n-train", type=int, default=20000)
    ap.add_argument("--n-eval", type=int, default=200)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    cities = CITIES[:]
    rng.shuffle(cities)
    eval_cities, train_cities = cities[:10], cities[10:]
    nums = list(range(1, 100))
    rng.shuffle(nums)
    eval_nums, train_nums = nums[:15], nums[15:]

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with open(f"{out}_train.jsonl", "w") as f:
        for _ in range(args.n_train):
            msgs, tools = system(rng, rng.choice([[WEATHER, ADD], [ADD, WEATHER], [WEATHER], [ADD]]))
            for _ in range(rng.choice([1, 1, 1, 2])):  # some multi-turn conversations
                kind = sample_turn(rng, train_cities, train_nums)
                if kind[1] and kind[1]["name"] not in {t["name"] for t in tools}:
                    kind = chat_turn(rng)
                msgs += kind[2]
            f.write(json.dumps({"messages": msgs, "tools": tools}) + "\n")
    with open(f"{out}_eval.jsonl", "w") as f:
        for _ in range(args.n_eval):
            msgs, tools = system(rng, [WEATHER, ADD])
            q, call, _ = sample_turn(rng, eval_cities, eval_nums)
            f.write(json.dumps({"messages": msgs + [{"role": "user", "content": q}], "tools": tools, "expected": call}) + "\n")
    print(f"wrote {args.n_train} train conversations and {args.n_eval} eval prompts to {out}_*.jsonl")


if __name__ == "__main__":
    main()
