#!/usr/bin/env python3
"""Download SYNTH parquet files and tokenize them into uint16 token shards.

Each parquet file becomes one shard: data/train/synth_NNN.bin. Finished shards are skipped,
so this script can be stopped and rerun at any time. One file (by default the last, 500) is
held out as validation data.

Examples:
    python prepare_data.py --files 1-20             # ~20 of the 500 files
    python prepare_data.py --files 1-500 --delete-parquet
    python prepare_data.py --files 1-5 --lang all   # keep every language
"""

import argparse
import os
import time
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from synthlm.data import TOKEN_DTYPE
from synthlm.formatting import format_row, load_tokenizer

REPO = "PleIAs/SYNTH"
COLUMNS = ["language", "query", "synthetic_reasoning", "synthetic_answer"]


def parse_range(spec):
    out = []
    for part in spec.split(","):
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def tokenize_file(parquet_path, out_path, tok, langs, batch_rows, max_tokens=None):
    tmp = out_path.with_suffix(".bin.tmp")
    n_tokens = n_rows = 0
    with open(tmp, "wb") as f:
        for batch in pq.ParquetFile(parquet_path).iter_batches(batch_size=batch_rows, columns=COLUMNS):
            rows = batch.to_pylist()
            if langs:
                rows = [r for r in rows if r["language"] in langs]
            if not rows:
                continue
            encs = tok.encode_batch([format_row(r) for r in rows], add_special_tokens=False)
            ids = np.fromiter((i for e in encs for i in e.ids), dtype=TOKEN_DTYPE)
            ids.tofile(f)
            n_tokens += len(ids)
            n_rows += len(rows)
            if max_tokens and n_tokens >= max_tokens:
                break
    os.replace(tmp, out_path)  # atomic: a shard only exists once fully written
    return n_rows, n_tokens


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--files", default="1-10", help="parquet file numbers, e.g. '1-20' or '1,2,7' (1..500)")
    ap.add_argument("--val-file", type=int, default=500, help="file number held out for validation")
    ap.add_argument("--val-tokens", type=int, default=10_000_000, help="tokens to keep for validation")
    ap.add_argument("--lang", default="en", help="comma-separated language codes, or 'all'")
    ap.add_argument("--out", default="data")
    ap.add_argument("--batch-rows", type=int, default=2048)
    ap.add_argument("--delete-parquet", action="store_true", help="remove each raw file after tokenizing")
    args = ap.parse_args()

    langs = None if args.lang == "all" else set(args.lang.split(","))
    out = Path(args.out)
    (out / "train").mkdir(parents=True, exist_ok=True)
    (out / "val").mkdir(parents=True, exist_ok=True)
    raw = out / "raw"
    tok = load_tokenizer()
    assert tok.get_vocab_size() <= np.iinfo(TOKEN_DTYPE).max + 1

    jobs = [(args.val_file, out / "val" / f"synth_{args.val_file:03d}.bin", args.val_tokens)]
    jobs += [(n, out / "train" / f"synth_{n:03d}.bin", None) for n in parse_range(args.files) if n != args.val_file]

    total = 0
    for num, dest, max_tokens in jobs:
        if dest.exists():
            print(f"[skip] {dest} already exists")
            total += dest.stat().st_size // np.dtype(TOKEN_DTYPE).itemsize
            continue
        name = f"synth_{num:03d}.parquet"
        t0 = time.time()
        print(f"[download] {name}", flush=True)
        path = hf_hub_download(REPO, name, repo_type="dataset", local_dir=raw)
        print(f"[tokenize] {name} -> {dest}", flush=True)
        rows, ntok = tokenize_file(path, dest, tok, langs, args.batch_rows, max_tokens)
        total += ntok
        print(f"[done] {name}: {rows:,} rows, {ntok / 1e6:,.1f}M tokens in {time.time() - t0:.0f}s", flush=True)
        if args.delete_parquet:
            Path(path).unlink()

    print(f"Total tokens across listed shards: {total / 1e9:.2f}B")


if __name__ == "__main__":
    main()
