"""
Experiment B: Real RLVR / GRPO Post-Training on AdamW-Pretrained Qwen2.5-0.5B-Instruct
Task: Verifiable Multi-Step Integer Arithmetic (Mixed 2d x 2d Multiplication &
Signed 2-Term Arithmetic a*b - c*d) with 1-shot structured format.

Compares all 7 optimizers head-to-head:
  - AdamW
  - Muon (NS5)
  - Pion (Fan et al., arXiv:2605.19282 - fixed high-pass filter)
  - BulkBoost (Chaitanya et al., arXiv:2610.07497 - two-band MP-edge filter)
  - STM-Below & STM-Above (Goyal & Ramkumar, arXiv:2610.10965 - shifted-Gram selective NS)
  - WaveMuon (Ours - distribution-free 3-band spectral wavelet gating)

Logs:
  1. Held-out Pass@1 accuracy (128 strictly disjoint unseen test problems)
  2. Exact Schulman k3 KL divergence D_KL(pi_theta || pi_ref)
  3. General-language catastrophic forgetting (WikiText-2 held-out NLL before & after RLVR)
  4. Effective parameter update RMS across 6 representative Attention/MLP matrices
     (directly controlling for learning-rate confounds, cf. EchoMuon)
  5. Per-layer WaveMuon learned spectral gates (g_spike, g_mid, g_bulk) across depth & Attn/MLP
  6. Exact wall-clock sec/step and optimizer ms/step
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

sys.path.insert(0, "/content")
from wavemuon import HybridSpectralOptimizer


# =============================================================================
# 1. Procedural Verifiable Multi-Step Arithmetic Dataset & Exact Verifier
# =============================================================================

def generate_arithmetic_dataset(
    n_problems: int,
    seed: int = 42,
    exclude_keys: set = None,
) -> Tuple[List[Dict], set]:
    """
    Generates strictly disjoint verifiable 2-step integer arithmetic problems:
      - 50% 2-digit x 2-digit multiplication (a * b)
      - 50% 2-term signed arithmetic (a * b - c * d)
    Calibrated to ~38-44% base Pass@1 on Qwen2.5-0.5B-Instruct for rich GRPO variance.
    """
    rng = random.Random(seed)
    seen = set(exclude_keys) if exclude_keys is not None else set()
    problems = []
    while len(problems) < n_problems:
        if len(problems) % 2 == 0:
            a, b = rng.randint(13, 97), rng.randint(13, 97)
            key = ("mul2d", a, b)
            if key in seen:
                continue
            seen.add(key)
            prompt = (
                "Example: Compute 24 * 17.\n"
                "Answer: 24 * 10 + 24 * 7 = 240 + 168 = \\boxed{408}\n\n"
                f"Problem: Compute {a} * {b}.\n"
                "Answer:"
            )
            problems.append({"type": "mul2d", "prompt": prompt, "gold": a * b})
        else:
            a, b = rng.randint(15, 75), rng.randint(4, 9)
            c, d = rng.randint(12, 55), rng.randint(3, 9)
            key = ("sub2", a, b, c, d)
            if key in seen:
                continue
            seen.add(key)
            prompt = (
                "Example: Compute 23 * 7 - 15 * 4.\n"
                "Answer: 161 - 60 = \\boxed{101}\n\n"
                f"Problem: Compute {a} * {b} - {c} * {d}.\n"
                "Answer:"
            )
            problems.append({"type": "sub2", "prompt": prompt, "gold": a * b - c * d})
    return problems, seen


BOXED_RE = re.compile(r"\\boxed\{\s*(-?\d+)\s*\}")


def verify_arithmetic(completion: str, gold: int) -> Tuple[float, bool, bool]:
    """
    Inspects ONLY the first answer block (before any double newline) to prevent
    reward hacking via hallucinated follow-up problems.
    Returns (reward, exact_correct, valid_format):
      1.0 if \\boxed{N} appears in the first block and int(N) == gold
      0.1 if \\boxed{N} appears in the first block with a valid integer (wrong value)
      0.0 otherwise
    """
    first_block = completion.split("\n\n")[0].strip()
    first_line = first_block.split("\n")[0].strip()
    m = BOXED_RE.search(first_line)
    if not m:
        m = BOXED_RE.search(first_block)
    if not m:
        return 0.0, False, False
    try:
        val = int(m.group(1))
    except ValueError:
        return 0.0, False, False
    if val == gold:
        return 1.0, True, True
    return 0.1, False, True


# =============================================================================
# 2. Evaluation: Held-Out Pass@1 + WikiText-2 Catastrophic Forgetting NLL
# =============================================================================

@torch.no_grad()
def eval_arithmetic(
    model,
    tokenizer,
    eval_items: List[Dict],
    batch_size: int = 32,
    max_new_tokens: int = 36,
) -> Tuple[float, float]:
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    correct = 0
    formatted = 0
    total = len(eval_items)
    for i in range(0, total, batch_size):
        items = eval_items[i:i + batch_size]
        prompts = [it["prompt"] for it in items]
        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
        in_len = enc["input_ids"].size(1)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model.generate(
                **enc,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                pad_token_id=tokenizer.pad_token_id,
            )
        gens = tokenizer.batch_decode(out[:, in_len:], skip_special_tokens=True)
        for gen, item in zip(gens, items):
            _, ok, fmt = verify_arithmetic(gen, item["gold"])
            correct += int(ok)
            formatted += int(fmt)
    model.train()
    return correct / max(1, total), formatted / max(1, total)


@torch.no_grad()
def eval_forgetting_nll(model, val_input_ids: torch.Tensor) -> float:
    """Computes mean cross-entropy NLL on held-out WikiText-2 English prose."""
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    losses = []
    for i in range(val_input_ids.size(0)):
        seq = val_input_ids[i:i + 1].to(model.device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            out = model(input_ids=seq, labels=seq)
        losses.append(out.loss.item())
    model.train()
    return sum(losses) / len(losses)


def make_rl_optimizer(model, opt_name: str, lr: float):
    matrix_params, aux_params = [], []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and "embed_tokens" not in name and "lm_head" not in name:
            matrix_params.append(p)
        else:
            aux_params.append(p)

    if opt_name == "adamw":
        return torch.optim.AdamW(
            [{"params": matrix_params, "lr": lr, "weight_decay": 0.01},
             {"params": aux_params, "lr": lr, "weight_decay": 0.0}],
            betas=(0.9, 0.95), eps=1e-8,
        )
    else:
        return HybridSpectralOptimizer(
            [
                {"params": matrix_params, "use_matrix": True, "lr": lr, "weight_decay": 0.01},
                {"params": aux_params, "use_matrix": False, "lr": min(lr * 0.25, 1e-5), "weight_decay": 0.0},
            ],
            mode=opt_name,
            momentum=0.9,
            nesterov=True,
            rms_scale="moonlight",
            probe_every=4,     # Universal default J=4 (probes steps 2..11 continuously, then every 4 steps)
            ema_decay=0.92,
            c0=1.0,
            bf16=True,
        )


def compute_token_logprobs(model, input_ids, attention_mask, prompt_len):
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    with torch.amp.autocast("cuda", dtype=amp_dtype):
        logits = model(input_ids=input_ids, attention_mask=attention_mask).logits
    shift_logits = logits[:, prompt_len - 1:-1, :].float()
    shift_labels = input_ids[:, prompt_len:]
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_lp = log_probs.gather(-1, shift_labels.unsqueeze(-1)).squeeze(-1)
    return token_lp


# =============================================================================
# 3. Single GRPO Run
# =============================================================================

def run_grpo(
    model_id: str,
    ref_model,
    tokenizer,
    train_items: List[Dict],
    eval_items: List[Dict],
    forget_ids: torch.Tensor,
    base_acc: float,
    base_fmt: float,
    base_nll: float,
    opt_name: str,
    lr: float,
    steps: int = 50,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_new_tokens: int = 36,
    beta_kl: float = 0.02,
    eval_steps: List[int] = None,
    seed: int = 42,
):
    device = "cuda"
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    py_rng = random.Random(seed)
    if eval_steps is None:
        eval_steps = sorted(set([15, 30, steps]))

    load_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float32
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=load_dtype).to(device)
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()
    opt = make_rl_optimizer(model, opt_name, lr)

    # 6 representative hidden matrices across early/mid/late Attn & MLP for RMS measurement
    probe_params = [
        model.model.layers[2].self_attn.q_proj.weight,
        model.model.layers[2].mlp.down_proj.weight,
        model.model.layers[12].self_attn.q_proj.weight,
        model.model.layers[12].mlp.down_proj.weight,
        model.model.layers[21].self_attn.q_proj.weight,
        model.model.layers[21].mlp.down_proj.weight,
    ]

    acc_hist = [(0, round(base_acc, 4))]
    fmt_hist = [(0, round(base_fmt, 4))]
    kl_hist = []
    reward_hist = []
    gate_hist = []
    step_times = []
    opt_times_ms = []
    upd_rms_hist = []

    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        batch_items = [train_items[py_rng.randrange(len(train_items))] for _ in range(prompts_per_step)]
        batch_prompts = [it["prompt"] for it in batch_items]

        # 1. Rollout generation (KV cache enabled)
        model.eval()
        model.config.use_cache = True
        enc = tokenizer(batch_prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].size(1)
        rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype):
            seq_ids = model.generate(
                input_ids=rep_ids,
                attention_mask=rep_mask,
                max_new_tokens=max_new_tokens,
                do_sample=True,
                temperature=0.8,
                top_p=0.95,
                pad_token_id=tokenizer.pad_token_id,
            )
        model.config.use_cache = False
        model.train()

        comp_ids = seq_ids[:, prompt_len:]
        comp_texts = tokenizer.batch_decode(comp_ids, skip_special_tokens=True)

        eos_id = tokenizer.eos_token_id
        pad_id = tokenizer.pad_token_id
        comp_mask = (comp_ids != pad_id).float()
        is_eos = (comp_ids == eos_id)
        eos_cumsum = is_eos.cumsum(dim=1)
        comp_mask = comp_mask * ((eos_cumsum == 0) | ((eos_cumsum == 1) & is_eos)).float()
        full_mask = torch.cat([rep_mask, comp_mask.long()], dim=1)

        # 2. Verifiable rewards & group-relative advantages
        rewards = torch.zeros(prompts_per_step, group_size, device=device)
        for b in range(prompts_per_step):
            for g in range(group_size):
                idx = b * group_size + g
                r_val, _, _ = verify_arithmetic(comp_texts[idx], batch_items[b]["gold"])
                rewards[b, g] = r_val

        mean_r = rewards.mean(dim=1, keepdim=True)
        std_r = rewards.std(dim=1, keepdim=True)
        adv = torch.where(std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards))
        adv_flat = adv.view(-1)

        # 3. Reference log-probs (microbatched mb=16)
        n_total = seq_ids.size(0)
        mb = 16
        ref_lp_chunks = []
        with torch.no_grad():
            for s_i in range(0, n_total, mb):
                e_i = min(n_total, s_i + mb)
                ref_lp_chunks.append(compute_token_logprobs(ref_model, seq_ids[s_i:e_i], full_mask[s_i:e_i], prompt_len))
        ref_lp = torch.cat(ref_lp_chunks, dim=0)

        # 4. Policy log-probs & GRPO objective (microbatched mb=8 for safe T4 memory)
        opt.zero_grad(set_to_none=True)
        total_kl_val = 0.0
        mb_pol = 8
        for s_i in range(0, n_total, mb_pol):
            e_i = min(n_total, s_i + mb_pol)
            pol_lp = compute_token_logprobs(model, seq_ids[s_i:e_i], full_mask[s_i:e_i], prompt_len)
            r_lp = ref_lp[s_i:e_i]
            cm = comp_mask[s_i:e_i]
            a_mb = adv_flat[s_i:e_i].unsqueeze(1)

            # Schulman k3 unbiased non-negative KL estimator
            log_ratio_ref = (r_lp - pol_lp).clamp(-20.0, 20.0)
            kl_tok = torch.exp(log_ratio_ref) - log_ratio_ref - 1.0

            tok_loss = -(a_mb * pol_lp) + beta_kl * kl_tok
            denom = cm.sum().clamp_min(1.0)
            loss_mb = (tok_loss * cm).sum() / denom * ((e_i - s_i) / n_total)
            loss_mb.backward()
            total_kl_val += ((kl_tok * cm).sum() / denom).item() * ((e_i - s_i) / n_total)

        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        before_snaps = [p.detach().float().clone() for p in probe_params]
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t_opt) * 1000.0
        opt_times_ms.append(opt_ms)

        rms_vals = [(p.detach().float() - pb).pow(2).mean().sqrt().item() for p, pb in zip(probe_params, before_snaps)]
        upd_rms_hist.append(sum(rms_vals) / len(rms_vals))

        step_times.append(time.perf_counter() - t0)
        kl_hist.append(round(total_kl_val, 5))
        reward_hist.append(round(rewards.mean().item(), 4))

        if step in eval_steps:
            model.config.use_cache = True
            acc, fmt = eval_arithmetic(model, tokenizer, eval_items, max_new_tokens=max_new_tokens)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            fmt_hist.append((step, round(fmt, 4)))
            g_str = ""
            if isinstance(opt, HybridSpectralOptimizer) and opt_name == "wavemuon":
                gs = opt.get_gate_summary()
                gate_hist.append((step, [round(v, 3) for v in gs["mean"]]))
                g_str = f" | gates={gate_hist[-1][1]}"
            print(
                f"    step {step:2d}/{steps} | acc={acc:.4f} (fmt={fmt:.3f}) | "
                f"KL={total_kl_val:.4f} | r={rewards.mean().item():.3f} | "
                f"rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms{g_str}",
                flush=True,
            )

    final_nll = eval_forgetting_nll(model, forget_ids)

    # Collect depth- and module-resolved WaveMuon spectral gates
    layer_group_gates = {}
    if opt_name == "wavemuon":
        attn_g, mlp_g = [], []
        early_g, mid_g, late_g = [], [], []
        per_layer_attn, per_layer_mlp = {}, {}
        for name, p in model.named_parameters():
            st = opt.state.get(p, {})
            if "g" not in st:
                continue
            gv = st["g"]
            m_idx = re.search(r"layers\.(\d+)\.", name)
            l_idx = int(m_idx.group(1)) if m_idx else -1
            if "self_attn" in name:
                attn_g.append(gv)
                per_layer_attn.setdefault(l_idx, []).append(gv)
            elif "mlp" in name:
                mlp_g.append(gv)
                per_layer_mlp.setdefault(l_idx, []).append(gv)
            if 0 <= l_idx < 8:
                early_g.append(gv)
            elif 8 <= l_idx < 16:
                mid_g.append(gv)
            elif l_idx >= 16:
                late_g.append(gv)
        if attn_g:
            layer_group_gates["self_attn_mean"] = torch.tensor(attn_g).mean(0).round(decimals=3).tolist()
        if mlp_g:
            layer_group_gates["mlp_mean"] = torch.tensor(mlp_g).mean(0).round(decimals=3).tolist()
        if early_g:
            layer_group_gates["early_0_7"] = torch.tensor(early_g).mean(0).round(decimals=3).tolist()
        if mid_g:
            layer_group_gates["mid_8_15"] = torch.tensor(mid_g).mean(0).round(decimals=3).tolist()
        if late_g:
            layer_group_gates["late_16_23"] = torch.tensor(late_g).mean(0).round(decimals=3).tolist()
        layer_group_gates["by_depth_attn"] = {
            str(k): torch.tensor(v).mean(0).round(decimals=3).tolist() for k, v in sorted(per_layer_attn.items())
        }
        layer_group_gates["by_depth_mlp"] = {
            str(k): torch.tensor(v).mean(0).round(decimals=3).tolist() for k, v in sorted(per_layer_mlp.items())
        }

    del model, opt
    torch.cuda.empty_cache()

    return {
        "opt": opt_name,
        "lr": lr,
        "base_acc": round(base_acc, 4),
        "final_acc": acc_hist[-1][1],
        "peak_acc": max(v for _, v in acc_hist),
        "acc_hist": acc_hist,
        "fmt_hist": fmt_hist,
        "kl_hist": kl_hist,
        "mean_kl_all": round(sum(kl_hist) / max(1, len(kl_hist)), 5),
        "mean_kl_last15": round(sum(kl_hist[-15:]) / max(1, len(kl_hist[-15:])), 5),
        "max_kl": round(max(kl_hist), 5),
        "base_nll": round(base_nll, 4),
        "final_nll": round(final_nll, 4),
        "nll_forgetting": round(final_nll - base_nll, 4),
        "sec_per_step": round(sum(step_times) / len(step_times), 3),
        "opt_ms_per_step": round(sum(opt_times_ms) / len(opt_times_ms), 2),
        "mean_update_rms": round(sum(upd_rms_hist) / max(1, len(upd_rms_hist)), 8),
        "gate_hist": gate_hist,
        "layer_group_gates": layer_group_gates,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="Quick 10-step calibration smoke test")
    parser.add_argument("--steps", type=int, default=30)
    args = parser.parse_args()

    model_id = "Qwen/Qwen2.5-0.5B-Instruct"
    print("GPU:", torch.cuda.get_device_name(0), flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    ref_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    ref_model = AutoModelForCausalLM.from_pretrained(model_id, dtype=ref_dtype).to("cuda")
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    train_items, train_keys = generate_arithmetic_dataset(2000, seed=101)
    eval_items, _ = generate_arithmetic_dataset(128, seed=999, exclude_keys=train_keys)

    # Held-out WikiText-2 forgetting probe (32 chunks of 256 tokens)
    from datasets import load_dataset
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    prose = "\n".join([x for x in wt["text"] if len(x.strip()) > 40][:200])
    ids = tokenizer(prose, return_tensors="pt", truncation=False)["input_ids"][0]
    chunks = [ids[i:i + 256] for i in range(0, min(len(ids) - 256, 32 * 256), 256)]
    forget_ids = torch.stack(chunks)

    base_acc, base_fmt = eval_arithmetic(ref_model, tokenizer, eval_items)
    base_nll = eval_forgetting_nll(ref_model, forget_ids)
    print(f"Base {model_id}: Pass@1 = {base_acc:.4f} (fmt={base_fmt:.4f}), WikiText-2 NLL = {base_nll:.4f}", flush=True)

    if args.smoke:
        configs = [
            ("adamw",    1e-5),
            ("muon",     5e-5),
            ("muon",     1.5e-4),
            ("wavemuon", 5e-5),
            ("wavemuon", 1.5e-4),
        ]
        steps = 10
        eval_steps = [5, 10]
        out_path = "/content/exp_b_smoke.json"
    else:
        configs = [
            ("adamw",     1e-5),
            ("adamw",     3e-5),
            ("muon",      1.5e-5),   # RMS-matched control for WaveMuon 5e-5 (EchoMuon confound check)
            ("muon",      5e-5),
            ("muon",      1.5e-4),
            ("pion",      5e-5),
            ("pion",      1.5e-4),
            ("bulkboost", 5e-5),
            ("stm_below", 5e-5),
            ("stm_above", 5e-5),
            ("wavemuon",  5e-5),
            ("wavemuon",  1.5e-4),
        ]
        steps = args.steps
        eval_steps = sorted(set([10, 20, steps]))
        out_path = "/content/exp_b_rlvr_results.json"

    if os.path.exists(out_path) and not args.smoke:
        with open(out_path, "r") as f:
            results = json.load(f)
        done_keys = {(r["opt"], r["lr"]) for r in results.get("runs", [])}
        print(f"Resuming from {out_path}: {len(done_keys)} runs already completed.", flush=True)
    else:
        done_keys = set()
        results = {
            "model": model_id,
            "gpu": torch.cuda.get_device_name(0),
            "task": "mixed_2step_arithmetic_1shot",
            "steps": steps,
            "prompts_per_step": 4,
            "group_size": 8,
            "beta_kl": 0.02,
            "base_acc": round(base_acc, 4),
            "base_fmt": round(base_fmt, 4),
            "base_nll": round(base_nll, 4),
            "runs": [],
        }

    for opt_name, lr in configs:
        if (opt_name, lr) in done_keys:
            print(f"Skipping already completed: {opt_name} lr={lr:.1e}", flush=True)
            continue
        print(f"\n--- Running GRPO: {opt_name} (lr={lr:.1e}, steps={steps}) ---", flush=True)
        res = run_grpo(
            model_id, ref_model, tokenizer,
            train_items, eval_items, forget_ids,
            base_acc, base_fmt, base_nll,
            opt_name, lr, steps=steps, eval_steps=eval_steps,
        )
        results["runs"].append(res)
        print(
            f"  DONE {opt_name:10s} lr={lr:.1e} | peak={res['peak_acc']:.4f} final={res['final_acc']:.4f} | "
            f"KL15={res['mean_kl_last15']:.4f} (max={res['max_kl']:.4f}) | "
            f"dNLL={res['nll_forgetting']:+.4f} | rms={res['mean_update_rms']:.2e} | "
            f"{res['sec_per_step']:.2f}s/step (opt={res['opt_ms_per_step']:.0f}ms)",
            flush=True,
        )
        with open(out_path, "w") as f:
            json.dump(results, f, indent=2)

    print(f"\nSaved {out_path} successfully!", flush=True)


if __name__ == "__main__":
    main()
