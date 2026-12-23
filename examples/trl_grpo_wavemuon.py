"""
Drop-in Hugging Face TRL (GRPOTrainer) Integration Example for WaveMuon v4.1.

Demonstrates 1-line setup with automatic Per-Head Attention Gating (Correlation-Exact EB +
Trust-Region Cap), Vectorized 2D MoE Auto-Sleep, optional `@torch.compile` epilogue, and
optional Native Blockwise `int8` Momentum (`--mom-int8`) for RLVR / GRPO post-training
on Qwen2.5, Llama-3, or OLMoE models.

Usage:
    pip install torch transformers trl datasets
    python examples/trl_grpo_wavemuon.py --model Qwen/Qwen2.5-1.5B-Instruct --lr 5e-5 --mom-int8
"""

import argparse
import os
import re
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "src"))

import torch
from datasets import Dataset
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import GRPOConfig, GRPOTrainer

from wavemuon import WaveMuonV4


BOXED_RE = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")


def build_verifiable_math_dataset(n_samples: int = 512, seed: int = 42) -> Dataset:
    import random
    rng = random.Random(seed)
    rows = []
    for i in range(n_samples):
        if i % 2 == 0:
            a, b = rng.randint(13, 97), rng.randint(13, 97)
            prompt = (
                "Example: Compute 24 * 17.\n"
                "Answer: 24 * 10 + 24 * 7 = 240 + 168 = \\boxed{408}\n\n"
                f"Problem: Compute {a} * {b}.\n"
                "Answer:"
            )
            gold = a * b
        else:
            a, b = rng.randint(15, 75), rng.randint(4, 9)
            c, d = rng.randint(12, 55), rng.randint(3, 9)
            prompt = (
                "Example: Compute 23 * 7 - 15 * 4.\n"
                "Answer: 161 - 60 = \\boxed{101}\n\n"
                f"Problem: Compute {a} * {b} - {c} * {d}.\n"
                "Answer:"
            )
            gold = a * b - c * d
        rows.append({"prompt": prompt, "gold": str(gold)})
    return Dataset.from_list(rows)


def boxed_math_reward(completions, gold, **kwargs):
    rewards = []
    for comp, g in zip(completions, gold):
        text = comp if isinstance(comp, str) else comp[0]["content"]
        first_block = text.split("\n\n")[0].strip()
        m = BOXED_RE.search(first_block)
        if not m:
            rewards.append(0.0)
        elif m.group(1).strip() == str(g).strip():
            rewards.append(1.0)
        else:
            rewards.append(0.1)
    return rewards


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="Qwen/Qwen2.5-1.5B-Instruct")
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max_steps", type=int, default=40)
    parser.add_argument("--per_head", action="store_true", default=True)
    parser.add_argument("--per_expert", action="store_true", default=True)
    parser.add_argument("--mom_int8", action="store_true", default=False)
    parser.add_argument("--compile_epilogue", action="store_true", default=False)
    parser.add_argument("--output_dir", type=str, default="./outputs_trl_wavemuon")
    args = parser.parse_args()

    dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float32
    tokenizer = AutoTokenizer.from_pretrained(args.model, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model, dtype=dtype)

    # 1-Line WaveMuon v4.1 Drop-In Optimizer Setup!
    optimizer = WaveMuonV4.from_model(
        model,
        lr=args.lr,
        weight_decay=0.0,
        momentum=0.9,
        per_head=args.per_head,
        per_expert=args.per_expert,
        bucket_max_mb=256.0,
        mom_int8=args.mom_int8,
        mom_bf16=args.mom_int8,
        compile_epilogue=args.compile_epilogue,
        verbose=True,
    )

    dataset = build_verifiable_math_dataset(n_samples=512, seed=42)
    config = GRPOConfig(
        output_dir=args.output_dir,
        max_steps=args.max_steps,
        per_device_train_batch_size=4,
        num_generations=8,
        max_completion_length=40,
        beta=0.02,
        learning_rate=args.lr,
        bf16=(dtype == torch.bfloat16),
        logging_steps=5,
        save_strategy="no",
        report_to="none",
    )

    trainer = GRPOTrainer(
        model=model,
        processing_class=tokenizer,
        reward_funcs=boxed_math_reward,
        args=config,
        train_dataset=dataset,
        optimizers=(optimizer, None),
    )
    trainer.train()
    print("Final WaveMuon v4.1 gate summary:", optimizer.get_gate_summary())


if __name__ == "__main__":
    main()
