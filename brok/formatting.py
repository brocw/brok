"""How a SYNTH row becomes training text.

Follows the chat layout used by PleIAs' Baguettotron (see its chat_template.json):

    <|im_start|>user
    {query}<|im_end|>
    <|im_start|>assistant
    <think>
    {synthetic_reasoning}</think>
    {synthetic_answer}<|im_end|>
"""

TOKENIZER_REPO = "PleIAs/Baguettotron"
EOS = "<|im_end|>"


def format_row(row: dict) -> str:
    query = (row.get("query") or "").strip()
    reasoning = (row.get("synthetic_reasoning") or "").strip()
    answer = (row.get("synthetic_answer") or "").strip()
    return (
        f"<|im_start|>user\n{query}<|im_end|>\n"
        f"<|im_start|>assistant\n<think>\n{reasoning}</think>\n{answer}<|im_end|>\n"
    )


def format_prompt(query: str) -> str:
    return f"<|im_start|>user\n{query.strip()}<|im_end|>\n<|im_start|>assistant\n<think>\n"


def load_tokenizer():
    from huggingface_hub import hf_hub_download
    from tokenizers import Tokenizer

    return Tokenizer.from_file(hf_hub_download(TOKENIZER_REPO, "tokenizer.json"))
