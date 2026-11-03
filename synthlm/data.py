"""Token-shard loading.

Shards are flat uint16 arrays of token ids (documents separated by EOS), memory-mapped so
the dataset never has to fit in RAM.

Batches are sampled *statelessly*: the random windows for a given (seed, step, micro_step)
are always the same. That means resuming from a checkpoint only needs the step number to
reproduce the exact data order -- there is no loader state to save.
"""

from pathlib import Path

import numpy as np
import torch

TOKEN_DTYPE = np.uint16  # vocab is 65536, fits exactly


def _open_shards(paths):
    shards = [np.memmap(p, dtype=TOKEN_DTYPE, mode="r") for p in paths]
    return [s for s in shards if len(s) > 0]


class TokenSampler:
    def __init__(self, data_dir, split, seq_len, seed=0):
        paths = sorted(Path(data_dir, split).glob("*.bin"))
        if not paths:
            raise FileNotFoundError(f"No .bin shards in {Path(data_dir, split)} -- run prepare_data.py first")
        self.shards = _open_shards(paths)
        self.seq_len = seq_len
        self.seed = seed
        lengths = np.array([len(s) - seq_len - 1 for s in self.shards], dtype=np.int64)
        if (lengths <= 0).any():
            raise ValueError("A shard is shorter than seq_len+1; use a smaller seq_len or more data")
        self.weights = lengths / lengths.sum()
        self.max_start = lengths
        self.num_tokens = int(sum(len(s) for s in self.shards))

    def batch(self, batch_size, step, micro_step=0, device="cpu"):
        rng = np.random.default_rng([self.seed, step, micro_step])
        shard_ids = rng.choice(len(self.shards), size=batch_size, p=self.weights)
        x = np.empty((batch_size, self.seq_len + 1), dtype=np.int64)
        for i, sid in enumerate(shard_ids):
            start = rng.integers(0, self.max_start[sid])
            x[i] = self.shards[sid][start : start + self.seq_len + 1]
        t = torch.from_numpy(x)
        if device != "cpu":
            t = t.pin_memory().to(device, non_blocking=True)
        return t[:, :-1], t[:, 1:]
