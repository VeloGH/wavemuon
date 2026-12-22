"""
Reproducible GPU bf16 Optimizer Latency Scaling Benchmark for WaveMuon v2.

Measures end-to-end optimizer step time across 4 synthetic bf16 weight matrices at:
  - 1B Attention scale  : 1024 x 4096
  - 7B Attention scale  : 4096 x 4096
  - 7B MLP scale        : 4096 x 11008
comparing Muon (NS5), WaveMuon v1 (J=4), WaveMuon v2 (every-step block sketch, r=64),
and optional Per-Head mode (num_heads=16).

Protocol: 3 warmup steps + 12 timed steps with torch.cuda.synchronize() bracketing.
"""

import argparse
import json
import os
import sys
import time
import torch

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)

from wavemuon import WaveMuon


def bench_opt(opt, params, n_warmup: int = 3, n_steps: int = 12) -> float:
    for i in range(n_warmup + n_steps):
        for p in params:
            p.grad = torch.randn_like(p)
        if i == n_warmup:
            torch.cuda.synchronize()
            t0 = time.perf_counter()
        opt.step()
    torch.cuda.synchronize()
    return (time.perf_counter() - t0) / n_steps * 1000.0


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=3)
    parser.add_argument("--steps", type=int, default=12)
    parser.add_argument("--per_head", action="store_true")
    parser.add_argument("--out", type=str, default=None)
    args = parser.parse_args()

    assert torch.cuda.is_available(), "CUDA GPU required for bf16 latency benchmark."
    gpu = torch.cuda.get_device_name(0)
    print(f"GPU: {gpu} | layers={args.layers} | warmup={args.warmup} | steps={args.steps} | per_head={args.per_head}")

    shapes = [
        ("1024x4096_4L_ms", 1024, 4096),
        ("4096x4096_4L_ms", 4096, 4096),
        ("4096x11008_4L_ms", 4096, 11008),
    ]
    results = {"gpu": gpu, "layers": args.layers, "warmup": args.warmup, "steps": args.steps, "timings": {}}

    for key, m, n in shapes:
        torch.manual_seed(0)
        pm = [torch.nn.Parameter(torch.randn(m, n, device="cuda", dtype=torch.bfloat16)) for _ in range(args.layers)]
        pv1 = [torch.nn.Parameter(p.detach().clone()) for p in pm]
        pv2 = [torch.nn.Parameter(p.detach().clone()) for p in pm]

        om = WaveMuon([{"params": pm, "use_matrix": True, "lr": 1e-4}], mode="muon")
        ov1 = WaveMuon([{"params": pv1, "use_matrix": True, "lr": 1e-4}], mode="wavemuon_v1", probe_every=4)
        grp_v2 = {"params": pv2, "use_matrix": True, "lr": 1e-4}
        if args.per_head and (m % 16 == 0):
            grp_v2["num_heads"] = 16
            grp_v2["split_dim"] = 0
        ov2 = WaveMuon([grp_v2], mode="wavemuon", sketch_mode="block", sketch_cols=64)

        tm = bench_opt(om, pm, args.warmup, args.steps)
        tv1 = bench_opt(ov1, pv1, args.warmup, args.steps)
        tv2 = bench_opt(ov2, pv2, args.warmup, args.steps)
        results["timings"][key] = {
            "muon": round(tm, 2),
            "wavemuon_v1_J4": round(tv1, 2),
            "wavemuon_v2": round(tv2, 2),
        }
        print(f"  {m:4d}x{n:<5d} | Muon={tm:6.2f}ms (1.00x) | v1(J=4)={tv1:6.2f}ms ({tv1/tm:.2f}x) | v2={tv2:6.2f}ms ({tv2/tm:.2f}x)")
        del pm, pv1, pv2, om, ov1, ov2
        torch.cuda.empty_cache()

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
