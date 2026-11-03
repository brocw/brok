#!/usr/bin/env python3
"""Sanity-check the PyTorch + ROCm install and measure raw bf16 matmul throughput."""

import time

import torch

print(f"torch {torch.__version__} | HIP {torch.version.hip} | CUDA {torch.version.cuda}")
if not torch.cuda.is_available():
    raise SystemExit("No GPU visible to PyTorch. Check the ROCm wheel and that your user is in the 'render' and 'video' groups.")

props = torch.cuda.get_device_properties(0)
print(f"Device: {props.name} | {props.total_memory / 2**30:.1f} GiB | arch {getattr(props, 'gcnArchName', '?')}")

for n in (4096, 8192):
    a = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    b = torch.randn(n, n, device="cuda", dtype=torch.bfloat16)
    for _ in range(3):
        a @ b
    torch.cuda.synchronize()
    iters = 20
    t0 = time.time()
    for _ in range(iters):
        a @ b
    torch.cuda.synchronize()
    dt = (time.time() - t0) / iters
    print(f"bf16 matmul {n}x{n}: {2 * n**3 / dt / 1e12:.1f} TFLOPS")

q = torch.randn(16, 8, 1024, 64, device="cuda", dtype=torch.bfloat16)
torch.nn.functional.scaled_dot_product_attention(q, q, q, is_causal=True)
print("scaled_dot_product_attention: OK")
