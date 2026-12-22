"""
WaveMuon v2 Experiment B: VRAM-Adaptive Scaled RLVR / GRPO Post-Training Benchmark
  - On L4 (>= 20 GB) or higher: 3-seed Qwen/Qwen2.5-1.5B-Instruct GRPO comparing:
      * AdamW (1e-5)
      * Muon (1.5e-5 RMS-matched control, 5e-5 matched LR, 1.5e-4 collapse test)
      * Pion (5e-5, arXiv:2605.19282)
      * WaveMuon v1 (5e-5, exact v1 baseline)
      * WaveMuon v2 (5e-5, zero-extra-matmul + sketch + detrend + redist)
      * WaveMuon v2 + Per-Head (5e-5 and 1.5e-4 via WaveMuon.from_model)
  - On A100 / G4 / H100 (>= 38 GB): ALSO runs real 64-expert MoE GRPO on
      `allenai/OLMoE-1B-7B-0125-Instruct` validating `per_expert=True` Auto-Sleep,
      zero-grad fast-skip, optimizer speedup, and catastrophic forgetting!

Logs verifiable Pass@1 (128 disjoint unseen problems), Schulman k3 KL, WikiText-2
forgetting dNLL, 6-layer effective update RMS (EchoMuon LR-confound control),
exact optimizer ms/step, and per-head / per-expert gate telemetry.
"""

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
import json
import math
import random
import re
import sys
import time
from typing import Dict, List, Tuple

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from wavemuon import HybridSpectralOptimizer, WaveMuon


# =============================================================================
# 1. Calibrated Multi-Step Verifiable Arithmetic for 1.5B / 7B Models
# =============================================================================

def generate_hard_arithmetic(n_problems: int, seed: int = 42, exclude_keys: set = None) -> Tuple[List[Dict], set]:
    """
    3-step integer arithmetic calibrated for 1.5B-7B Instruct models (~30-55% base Pass@1):
      - 50% 3-digit x 2-digit multiplication: a * b (a in [112..498], b in [13..89])
      - 50% 3-term signed product sum: a * b - c * d + e * f
    """
    rng = random.Random(seed)
    seen = set(exclude_keys) if exclude_keys is not None else set()
    problems = []
    while len(problems) < n_problems:
        if len(problems) % 2 == 0:
            a, b = rng.randint(112, 498), rng.randint(13, 89)
            key = ("mul3x2", a, b)
            if key in seen:
                continue
            seen.add(key)
            prompt = (
                "Example: Compute 124 * 17.\n"
                "Answer: 124 * 10 + 124 * 7 = 1240 + 868 = \\boxed{2108}\n\n"
                f"Problem: Compute {a} * {b}.\n"
                "Answer:"
            )
            problems.append({"type": "mul3x2", "prompt": prompt, "gold": a * b})
        else:
            a, b = rng.randint(14, 65), rng.randint(6, 19)
            c, d = rng.randint(12, 55), rng.randint(5, 17)
            e, f = rng.randint(11, 45), rng.randint(4, 15)
            key = ("term3", a, b, c, d, e, f)
            if key in seen:
                continue
            seen.add(key)
            prompt = (
                "Example: Compute 23 * 7 - 15 * 4 + 12 * 6.\n"
                "Answer: 161 - 60 + 72 = \\boxed{173}\n\n"
                f"Problem: Compute {a} * {b} - {c} * {d} + {e} * {f}.\n"
                "Answer:"
            )
            problems.append({"type": "term3", "prompt": prompt, "gold": a * b - c * d + e * f})
    return problems, seen


BOXED_RE = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")


def verify_ans(completion: str, gold: int) -> Tuple[float, bool, bool]:
    first_block = completion.split("\n\n")[0].strip()
    first_line = first_block.split("\n")[0].strip()
    m = BOXED_RE.search(first_line) or BOXED_RE.search(first_block)
    if not m:
        return 0.0, False, False
    try:
        val = int(m.group(1))
    except ValueError:
        return 0.0, False, False
    if val == gold:
        return 1.0, True, True
    return 0.1, False, True


@torch.no_grad()
def eval_pass1(model, tokenizer, eval_items, batch_size=32, max_new_tokens=44):
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    correct, formatted = 0, 0
    for i in range(0, len(eval_items), batch_size):
        items = eval_items[i:i + batch_size]
        enc = tokenizer([it["prompt"] for it in items], return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].size(1)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False, pad_token_id=tokenizer.pad_token_id)
        gens = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for gen, it in zip(gens, items):
            _, ok, fmt = verify_ans(gen, it["gold"])
            correct += int(ok)
            formatted += int(fmt)
    model.train()
    return correct / max(1, len(eval_items)), formatted / max(1, len(eval_items))


@torch.no_grad()
def eval_forgetting_nll(model, forget_ids):
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    losses = []
    for i in range(forget_ids.size(0)):
        seq = forget_ids[i:i + 1].to(model.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(input_ids=seq, labels=seq)
        losses.append(out.loss.item())
    model.train()
    return sum(losses) / len(losses)


def make_rl_opt(model, opt_tag: str, lr: float):
    if opt_tag == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    elif opt_tag == "wavemuon_v2_ph":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=min(lr * 0.25, 1e-5),
            weight_decay=0.01, momentum=0.9, nesterov=True,
            per_head=True, per_expert=True, sketch_cols=64, detrend=True,
            redist_max=1.25, ema_decay=0.92, c0=1.0,
            sleep_thresh=0.03, sleep_patience=3, sleep_probe_every=4,
        )
    elif opt_tag == "wavemuon_v2":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=min(lr * 0.25, 1e-5),
            weight_decay=0.01, momentum=0.9, nesterov=True,
            per_head=False, per_expert=False, sketch_cols=64, detrend=True,
            redist_max=1.25, ema_decay=0.92, c0=1.0,
        )
    else:
        # muon, pion, wavemuon_v1
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=min(lr * 0.25, 1e-5),
            weight_decay=0.01, momentum=0.9, nesterov=True,
            per_head=False, per_expert=False, mode=opt_tag,
            ema_decay=0.92, probe_every=4,
        )


def compute_token_logprobs(model, input_ids, attention_mask, prompt_len):
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, prompt_len - 1:-1, :].float()
    shift_labels = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    return log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)


def select_probe_params(model):
    """Picks 6 representative 2D/3D matrices across early/mid/late layers for update-RMS tracking."""
    layers = model.model.layers
    nL = len(layers)
    idxs = [max(0, nL // 10), nL // 2, min(nL - 1, (9 * nL) // 10)]
    probes = []
    for li in idxs:
        blk = layers[li]
        probes.append(blk.self_attn.q_proj.weight)
        if hasattr(blk.mlp, "down_proj"):
            probes.append(blk.mlp.down_proj.weight)
        elif hasattr(blk.mlp, "experts"):
            exps = blk.mlp.experts
            if hasattr(exps, "__len__") and len(exps) > 0 and hasattr(exps[0], "down_proj"):
                probes.append(exps[0].down_proj.weight)
            elif hasattr(exps, "down_proj"):
                dp = exps.down_proj
                probes.append(dp.weight if hasattr(dp, "weight") else dp)
    return probes


def run_single_grpo(
    model_id: str,
    ref_model,
    tokenizer,
    train_items,
    eval_items,
    forget_ids,
    base_acc: float,
    base_nll: float,
    opt_tag: str,
    lr: float,
    seed: int = 42,
    steps: int = 30,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_new_tokens: int = 44,
    beta_kl: float = 0.02,
    mb_pol: int = 8,
):
    device = "cuda"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    py_rng = random.Random(seed)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    load_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    opt = make_rl_opt(model, opt_tag, lr)
    probe_params = select_probe_params(model)

    eval_steps = sorted(set([10, 20, steps]))
    acc_hist = [(0, round(base_acc, 4))]
    kl_hist, step_times, opt_times_ms, upd_rms_hist = [], [], [], []

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        batch_items = [train_items[py_rng.randrange(len(train_items))] for _ in range(prompts_per_step)]
        enc = tokenizer([it["prompt"] for it in batch_items], return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].size(1)
        rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

        model.eval()
        model.config.use_cache = True
        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            seq_ids = model.generate(
                input_ids=rep_ids, attention_mask=rep_mask,
                max_new_tokens=max_new_tokens, do_sample=True,
                temperature=0.8, top_p=0.95, pad_token_id=tokenizer.pad_token_id,
            )
        model.config.use_cache = False
        model.train()

        comp_ids = seq_ids[:, prompt_len:]
        comp_texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)
        eos_id, pad_id = tokenizer.eos_token_id, tokenizer.pad_token_id
        comp_mask = (comp_ids != pad_id).float()
        is_eos = (comp_ids == eos_id)
        eos_cs = is_eos.cumsum(dim=1)
        comp_mask = comp_mask * ((eos_cs == 0) | ((eos_cs == 1) & is_eos)).float()
        full_mask = torch.cat([rep_mask, comp_mask.long()], dim=1)

        rewards = torch.zeros(prompts_per_step, group_size, device=device)
        for b in range(prompts_per_step):
            for g in range(group_size):
                r_val, _, _ = verify_ans(comp_texts[b * group_size + g], batch_items[b]["gold"])
                rewards[b, g] = r_val
        mean_r = rewards.mean(dim=1, keepdim=True)
        std_r = rewards.std(dim=1, keepdim=True)
        adv_flat = torch.where(std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards)).view(-1)

        n_total = seq_ids.size(0)
        ref_chunks = []
        with torch.no_grad():
            for si in range(0, n_total, 16):
                ei = min(n_total, si + 16)
                ref_chunks.append(compute_token_logprobs(ref_model, seq_ids[si:ei], full_mask[si:ei], prompt_len))
        ref_lp = torch.cat(ref_chunks, dim=0)

        opt.zero_grad(set_to_none=True)
        total_kl = 0.0
        for si in range(0, n_total, mb_pol):
            ei = min(n_total, si + mb_pol)
            pol_lp = compute_token_logprobs(model, seq_ids[si:ei], full_mask[si:ei], prompt_len)
            cm = comp_mask[si:ei]
            log_ratio = (ref_lp[si:ei] - pol_lp).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_ratio) - log_ratio - 1.0
            tok_loss = -(adv_flat[si:ei].unsqueeze(1) * pol_lp) + beta_kl * kl_tok
            denom = cm.sum().clamp_min(1.0)
            ((tok_loss * cm).sum() / denom * ((ei - si) / n_total)).backward()
            total_kl += ((kl_tok * cm).sum() / denom).item() * ((ei - si) / n_total)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        snaps = [p.detach().float().clone() for p in probe_params]
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t_opt) * 1000.0
        opt_times_ms.append(opt_ms)
        rms_vals = [(p.detach().float() - pb).pow(2).mean().sqrt().item() for p, pb in zip(probe_params, snaps)]
        upd_rms_hist.append(sum(rms_vals) / len(rms_vals))
        step_times.append(time.perf_counter() - t0)
        kl_hist.append(round(total_kl, 5))

        if step in eval_steps:
            model.config.use_cache = True
            acc, fmt = eval_pass1(model, tokenizer, eval_items, max_new_tokens=max_new_tokens)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            g_str = ""
            if isinstance(opt, HybridSpectralOptimizer) and "wavemuon" in opt_tag:
                gs = opt.get_gate_summary()
                g_str = f" | g={[round(x, 3) for x in gs['mean']]}"
                if "moe_total_skip_rate" in gs:
                    g_str += f" | moe_skip={100*gs['moe_total_skip_rate']:.1f}%"
            print(f"    [{opt_tag} s={seed}] step {step:2d}/{steps} | acc={acc:.4f} | KL={total_kl:.4f} | rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms{g_str}", flush=True)

    final_nll = eval_forgetting_nll(model, forget_ids)
    gate_summary = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}

    del model, opt
    torch.cuda.empty_cache()

    return {
        "model": model_id,
        "opt": opt_tag,
        "lr": lr,
        "seed": seed,
        "base_acc": round(base_acc, 4),
        "peak_acc": max(v for _, v in acc_hist),
        "final_acc": acc_hist[-1][1],
        "acc_hist": acc_hist,
        "kl_hist": kl_hist,
        "mean_kl_last15": round(sum(kl_hist[-15:]) / max(1, len(kl_hist[-15:])), 5),
        "max_kl": round(max(kl_hist), 5),
        "base_nll": round(base_nll, 4),
        "final_nll": round(final_nll, 4),
        "nll_forgetting": round(final_nll - base_nll, 4),
        "mean_update_rms": round(sum(upd_rms_hist) / max(1, len(upd_rms_hist)), 8),
        "opt_ms_per_step": round(sum(opt_times_ms) / len(opt_times_ms), 2),
        "sec_per_step": round(sum(step_times) / len(step_times), 3),
        "gate_summary": gate_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=30)
    parser.add_argument("--skip_moe", action="store_true")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok}", flush=True)

    # Track 1: Qwen2.5-1.5B-Instruct (Multi-Seed 3x + RMS-matched control + v1 vs v2 vs Per-Head)
    model_id = "Qwen/Qwen2.5-1.5B-Instruct"
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    ref_dtype = torch.bfloat16 if bf16_ok else torch.float16
    ref_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=ref_dtype).to("cuda").eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    train_items, train_keys = generate_hard_arithmetic(2000, seed=101)
    eval_items, _ = generate_hard_arithmetic(128, seed=999, exclude_keys=train_keys)

    from datasets import load_dataset
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    prose = "\n".join([x for x in wt["text"] if len(x.strip()) > 40][:200])
    ids = tokenizer(prose, return_tensors="pt", truncation=False)["input_ids"][0]
    forget_ids = torch.stack([ids[i:i + 256] for i in range(0, min(len(ids) - 256, 32 * 256), 256)])

    base_acc, base_fmt = eval_pass1(ref_model, tokenizer, eval_items)
    base_nll = eval_forgetting_nll(ref_model, forget_ids)
    print(f"Base {model_id}: Pass@1={base_acc:.4f} (fmt={base_fmt:.4f}), WikiText-2 NLL={base_nll:.4f}", flush=True)

    out_path = "/content/exp_v2_rlvr_results.json"
    if os.path.exists(out_path):
        with open(out_path) as f:
            results = json.load(f)
        done = {(r["model"], r["opt"], r["lr"], r["seed"]) for r in results["runs"]}
    else:
        done = set()
        results = {"gpu": gpu_name, "vram_gb": round(vram_gb, 1), "bf16": bf16_ok, "runs": []}

    # Core 3-seed head-to-head + 1-seed ablations (v1 vs v2 vs aggressive collapse)
    schedule_1_5b = [
        # 3 seeds on core comparison + RMS-matched Muon control!
        ("adamw",          1.0e-5, [42, 43, 44]),
        ("muon",           1.5e-5, [42, 43, 44]),
        ("muon",           5.0e-5, [42, 43, 44]),
        ("pion",           5.0e-5, [42, 43, 44]),
        ("wavemuon_v2_ph", 5.0e-5, [42, 43, 44]),
        # Direct v1 vs v2 (no per_head) vs aggressive LR collapse ablations
        ("wavemuon_v1",    5.0e-5, [42]),
        ("wavemuon_v2",    5.0e-5, [42]),
        ("muon",           1.5e-4, [42]),
        ("wavemuon_v2_ph", 1.5e-4, [42]),
    ]

    for opt_tag, lr, seeds in schedule_1_5b:
        for s in seeds:
            if (model_id, opt_tag, lr, s) in done:
                continue
            print(f"\n--- Track 1 (1.5B GRPO): {opt_tag} lr={lr:.1e} seed={s} ---", flush=True)
            r = run_single_grpo(
                model_id, ref_model, tokenizer, train_items, eval_items, forget_ids,
                base_acc, base_nll, opt_tag, lr, seed=s, steps=args.steps,
                mb_pol=8 if vram_gb < 35 else 16,
            )
            results["runs"].append(r)
            done.add((model_id, opt_tag, lr, s))
            print(
                f"  DONE {opt_tag:15s} lr={lr:.1e} s={s} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} | "
                f"KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} | rms={r['mean_update_rms']:.2e} | opt={r['opt_ms_per_step']:.0f}ms",
                flush=True,
            )
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)

    del ref_model
    torch.cuda.empty_cache()

    # Track 2: Real 64-Expert MoE GRPO (OLMoE-1B-7B-0125-Instruct) when VRAM >= 38 GB (A100/G4/H100)
    if (not args.skip_moe) and vram_gb >= 38.0:
        moe_id = "allenai/OLMoE-1B-7B-0125-Instruct"
        print(f"\n=== TRACK 2: REAL 64-EXPERT MoE GRPO ({moe_id}) ===", flush=True)
        tok_m = AutoTokenizer.from_pretrained(moe_id, padding_side="left")
        if tok_m.pad_token is None:
            tok_m.pad_token = tok_m.eos_token
        ref_m = AutoModelForCausalLM.from_pretrained(moe_id, dtype=torch.bfloat16).to("cuda").eval()
        for p in ref_m.parameters():
            p.requires_grad_(False)
        ids_m = tok_m(prose, return_tensors="pt", truncation=False)["input_ids"][0]
        forget_m = torch.stack([ids_m[i:i + 256] for i in range(0, min(len(ids_m) - 256, 32 * 256), 256)])
        base_acc_m, _ = eval_pass1(ref_m, tok_m, eval_items)
        base_nll_m = eval_forgetting_nll(ref_m, forget_m)
        print(f"Base {moe_id}: Pass@1={base_acc_m:.4f}, WikiText-2 NLL={base_nll_m:.4f}", flush=True)

        for opt_tag, lr in [("muon", 5.0e-5), ("wavemuon_v2", 5.0e-5), ("wavemuon_v2_ph", 5.0e-5)]:
            if (moe_id, opt_tag, lr, 42) in done:
                continue
            print(f"\n--- Track 2 (OLMoE-1B-7B GRPO): {opt_tag} lr={lr:.1e} ---", flush=True)
            r = run_single_grpo(
                moe_id, ref_m, tok_m, train_items, eval_items, forget_m,
                base_acc_m, base_nll_m, opt_tag, lr, seed=42, steps=20, mb_pol=4,
            )
            results["runs"].append(r)
            done.add((moe_id, opt_tag, lr, 42))
            with open(out_path, "w") as f:
                json.dump(results, f, indent=2)
        del ref_m
        torch.cuda.empty_cache()

    print(f"\nSaved {out_path} successfully!", flush=True)


if __name__ == "__main__":
    main()
