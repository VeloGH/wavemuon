"""
WaveMuon v4.1 Final Pre-Paper A100 Verification Suite.

Runs two targeted, apples-to-apples GPU benchmarks before writing the WaveMuon v4 paper:
  Track 1: Qwen2.5-1.5B-Instruct 60-Step GRPO RLVR — AdamW baseline (lr=1e-5, seeds 42 & 43),
           matching Track C3 of exp_v41_gpu_eval.py (exact prompts, eval set, forgetting NLL,
           eval_steps=[15, 30, 45, 60], weight_decay=0.0).
  Track 2: 6.9B 64-Expert allenai/OLMoE-1B-7B-0125-Instruct GRPO RLVR (20 steps, lr=5e-5, s=42)
           Native GPU Blockwise int8 Momentum Showcase (mom_int8=True, mom_bf16=True,
           mom_offload=False -> 0.0 MB CPU momentum offload!), proving <40 GB peak VRAM
           with ref_model CPU-swapped during backward/opt.step() and comparing:
             - wavemuon_v41_as_i8 (per-head + per-expert + auto-sleep, on-GPU int8)
             - wavemuon_v41_i8    (per-expert, no sleep, on-GPU int8)
             - muon_i8            (bucketed Muon NS5, on-GPU int8)
"""

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import argparse
import gc
import json
import sys
import time

import torch
import torch.nn as nn

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
for p_dir in (SCRIPT_DIR, "/content"):
    if p_dir not in sys.path:
        sys.path.insert(0, p_dir)

from exp_v2_rlvr_scale import (
    compute_token_logprobs,
    eval_forgetting_nll,
    eval_pass1,
    generate_hard_arithmetic,
    verify_ans,
)


def save_json(path: str, data: dict):
    with open(path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def _opt_state_bytes(opt) -> dict:
    """Measures exact optimizer state footprint split by GPU vs CPU and matrix-momentum vs aux."""
    gpu_mom = 0
    cpu_mom = 0
    gpu_aux = 0
    cpu_aux = 0
    for st in opt.state.values():
        for k, v in st.items():
            if k == "M":
                if isinstance(v, dict) and v.get("int8", False):
                    for tk in ("q", "scale"):
                        t = v[tk]
                        nb = t.numel() * t.element_size()
                        if t.is_cuda:
                            gpu_mom += nb
                        else:
                            cpu_mom += nb
                elif isinstance(v, torch.Tensor):
                    nb = v.numel() * v.element_size()
                    if v.is_cuda:
                        gpu_mom += nb
                    else:
                        cpu_mom += nb
            elif isinstance(v, torch.Tensor):
                nb = v.numel() * v.element_size()
                if v.is_cuda:
                    gpu_aux += nb
                else:
                    cpu_aux += nb
    return {
        "mom_gpu_mb": round(gpu_mom / 1e6, 2),
        "mom_cpu_mb": round(cpu_mom / 1e6, 2),
        "aux_gpu_mb": round(gpu_aux / 1e6, 2),
        "aux_cpu_mb": round(cpu_aux / 1e6, 2),
        "total_gpu_mb": round((gpu_mom + gpu_aux) / 1e6, 2),
        "total_cpu_mb": round((cpu_mom + cpu_aux) / 1e6, 2),
    }


def build_opt(model: nn.Module, opt_tag: str, lr: float, is_moe: bool = False):
    if opt_tag == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.0)

    from wavemuon import WaveMuon, WaveMuonV4

    aux_lr = min(lr * 0.25, 1e-5)
    if opt_tag == "wavemuon_v41_as_i8":
        return WaveMuonV4.from_model(
            model,
            lr=lr,
            aux_lr=aux_lr,
            weight_decay=0.0,
            momentum=0.9,
            nesterov=True,
            per_head=True,
            per_expert=is_moe,
            ema_decay=0.92,
            redist_max=1.25,
            bucket_max_mb=128.0,
            mom_int8=True,
            mom_bf16=True,
            mom_offload=False,
            sleep_thresh=0.05,
            sleep_patience=2,
            sleep_probe_every=4,
        )
    elif opt_tag == "wavemuon_v41_i8":
        return WaveMuonV4.from_model(
            model,
            lr=lr,
            aux_lr=aux_lr,
            weight_decay=0.0,
            momentum=0.9,
            nesterov=True,
            per_head=False,
            per_expert=is_moe,
            ema_decay=0.92,
            redist_max=1.25,
            bucket_max_mb=128.0,
            mom_int8=True,
            mom_bf16=True,
            mom_offload=False,
            sleep_thresh=0.0,
            sleep_patience=999,
            sleep_probe_every=4,
        )
    elif opt_tag == "muon_i8":
        return WaveMuon.from_model(
            model,
            lr=lr,
            aux_lr=aux_lr,
            weight_decay=0.0,
            momentum=0.9,
            nesterov=True,
            per_head=False,
            per_expert=False,
            mode="muon",
            bucket_max_mb=128.0,
            mom_int8=True,
            mom_bf16=True,
            mom_offload=False,
        )
    else:
        raise ValueError(f"Unknown opt_tag: {opt_tag}")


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
    steps: int = 60,
    eval_steps=None,
    prompts_per_step: int = 4,
    group_size: int = 8,
    max_new_tokens: int = 44,
    beta_kl: float = 0.02,
    mb_pol: int = 16,
    mb_ref: int = 16,
    swap_ref_from_cpu: bool = False,
    device: str = "cuda",
):
    from transformers import AutoModelForCausalLM

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()

    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=amp_dtype).to(device)
    model.gradient_checkpointing_enable()
    model.config.use_cache = False

    is_moe = ("olmoe" in model_id.lower() or "moe" in model_id.lower())
    opt = build_opt(model, opt_tag, lr, is_moe=is_moe)

    probe_params = []
    for name, p in model.named_parameters():
        if p.ndim == 2 and any(k in name for k in (".layers.2.", ".layers.8.", ".layers.14.", ".layers.24.")):
            if any(k in name for k in ("q_proj", "down_proj", "o_proj")):
                probe_params.append(p)
                if len(probe_params) >= 6:
                    break

    if eval_steps is None:
        eval_steps = sorted(set(range(15, steps + 1, 15)) | {steps})
    else:
        eval_steps = sorted(set(eval_steps))

    acc_hist = [(0, round(base_acc, 4))]
    kl_hist, upd_rms_hist, opt_times_ms, step_times = [], [], [], []
    peak_train_vram_mb = 0.0
    peak_ref_vram_mb = 0.0

    for step in range(1, steps + 1):
        t0 = time.perf_counter()
        batch_items = [
            train_items[((seed * 97 + step * prompts_per_step + i) % len(train_items))]
            for i in range(prompts_per_step)
        ]
        prompts = [it["prompt"] for it in batch_items]

        enc = tokenizer(prompts, return_tensors="pt", padding=True).to(device)
        prompt_len = enc["input_ids"].size(1)
        rep_ids = enc["input_ids"].repeat_interleave(group_size, dim=0)
        rep_mask = enc["attention_mask"].repeat_interleave(group_size, dim=0)

        model.eval()
        model.config.use_cache = True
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
        adv_flat = torch.where(
            std_r > 1e-4, (rewards - mean_r) / (std_r + 1e-4), torch.zeros_like(rewards)
        ).view(-1)

        n_total = seq_ids.size(0)
        ref_chunks = []
        if swap_ref_from_cpu:
            # Gradients are already freed (0 GB); swap ref_model to GPU only for no-grad logprobs
            opt.zero_grad(set_to_none=True)
            torch.cuda.empty_cache()
            ref_model.to(device)
        with torch.no_grad():
            for si in range(0, n_total, mb_ref):
                ei = min(n_total, si + mb_ref)
                ref_chunks.append(
                    compute_token_logprobs(ref_model, seq_ids[si:ei], full_mask[si:ei], prompt_len)
                )
        cur_ref_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        if cur_ref_mb > peak_ref_vram_mb:
            peak_ref_vram_mb = cur_ref_mb
        if swap_ref_from_cpu:
            ref_model.to("cpu")
            torch.cuda.empty_cache()
        ref_lp = torch.cat(ref_chunks, dim=0)
        del ref_chunks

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

        del seq_ids, comp_ids, full_mask, ref_lp, adv_flat, rep_ids, rep_mask, enc
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        snaps = [p.detach().float().clone() for p in probe_params]
        torch.cuda.synchronize()
        t_opt = time.perf_counter()
        opt.step()
        torch.cuda.synchronize()
        opt_ms = (time.perf_counter() - t_opt) * 1000.0
        cur_train_mb = torch.cuda.memory_allocated() / (1024 ** 2)
        if cur_train_mb > peak_train_vram_mb:
            peak_train_vram_mb = cur_train_mb
        opt_times_ms.append(opt_ms)
        opt.zero_grad(set_to_none=True)

        rms_vals = [(p.detach().float() - pb).pow(2).mean().sqrt().item() for p, pb in zip(probe_params, snaps)]
        upd_rms_hist.append(sum(rms_vals) / len(rms_vals))
        step_times.append(time.perf_counter() - t0)
        kl_hist.append(round(total_kl, 5))

        if step in (1, 2, 3, 5):
            g_str = ""
            if hasattr(opt, "get_gate_summary"):
                gs = opt.get_gate_summary()
                g_str = f" | g={[round(x, 3) for x in gs['mean']]}"
            pk_now = torch.cuda.max_memory_allocated() / (1024 ** 2)
            print(
                f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | KL={total_kl:.4f} "
                f"| rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms | step={step_times[-1]:.2f}s "
                f"| peak_vram={pk_now:.0f}MB{g_str}",
                flush=True,
            )

        if step in eval_steps:
            model.config.use_cache = True
            acc, _ = eval_pass1(model, tokenizer, eval_items, max_new_tokens=max_new_tokens)
            model.config.use_cache = False
            acc_hist.append((step, round(acc, 4)))
            g_str = ""
            if hasattr(opt, "get_gate_summary"):
                gs = opt.get_gate_summary()
                g_str = f" | g={[round(x, 3) for x in gs['mean']]}"
                if "moe_total_skip_rate" in gs:
                    g_str += (
                        f" | moe_skip={100*gs['moe_total_skip_rate']:.1f}% "
                        f"(sleep={100*gs['moe_sleep_skip_rate']:.1f}%)"
                    )
            print(
                f"    [{opt_tag} lr={lr:.1e} s={seed}] step {step:2d}/{steps} | acc={acc:.4f} "
                f"| KL={total_kl:.4f} | rms={upd_rms_hist[-1]:.2e} | opt={opt_ms:.0f}ms{g_str}",
                flush=True,
            )

    final_nll = eval_forgetting_nll(model, forget_ids)
    gate_summary = opt.get_gate_summary() if hasattr(opt, "get_gate_summary") else {}
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    state_mem = _opt_state_bytes(opt)

    del model, opt
    gc.collect()
    torch.cuda.empty_cache()

    return {
        "model": model_id,
        "opt": opt_tag,
        "lr": lr,
        "seed": seed,
        "steps": steps,
        "base_acc": round(base_acc, 4),
        "peak_acc": max(v for _, v in acc_hist),
        "final_acc": acc_hist[-1][1],
        "acc_hist": acc_hist,
        "kl_hist": kl_hist,
        "kl_step3": kl_hist[2] if len(kl_hist) >= 3 else 0.0,
        "mean_kl_last15": round(sum(kl_hist[-15:]) / max(1, len(kl_hist[-15:])), 5),
        "max_kl": round(max(kl_hist), 5),
        "base_nll": round(base_nll, 4),
        "final_nll": round(final_nll, 4),
        "nll_forgetting": round(final_nll - base_nll, 4),
        "mean_update_rms": round(sum(upd_rms_hist) / max(1, len(upd_rms_hist)), 8),
        "step1_rms": round(upd_rms_hist[0], 8) if upd_rms_hist else 0.0,
        "opt_ms_per_step": round(sum(opt_times_ms) / len(opt_times_ms), 2),
        "sec_per_step": round(sum(step_times) / len(step_times), 3),
        "peak_vram_mb": round(peak_mb, 1),
        "peak_train_vram_mb": round(peak_train_vram_mb, 1),
        "peak_ref_vram_mb": round(peak_ref_vram_mb, 1),
        "opt_state_mem": state_mem,
        "gate_summary": gate_summary,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", type=str, default="/content/exp_v41_final_a100_results.json")
    parser.add_argument("--tracks", type=str, default="12")
    args = parser.parse_args()

    gpu_name = torch.cuda.get_device_name(0)
    vram_gb = torch.cuda.get_device_properties(0).total_memory / 1e9
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | VRAM: {vram_gb:.1f} GB | bf16: {bf16_ok}", flush=True)

    if os.path.exists(args.out):
        with open(args.out, encoding="utf-8") as f:
            results = json.load(f)
    else:
        results = {
            "gpu": gpu_name,
            "vram_gb": round(vram_gb, 1),
            "bf16": bf16_ok,
            "track1_qwen15b_60step_adamw": [],
            "track2_olmoe_native_int8": [],
        }

    from datasets import load_dataset
    from transformers import AutoModelForCausalLM, AutoTokenizer

    train_items, train_keys = generate_hard_arithmetic(2000, seed=101)
    eval_items, _ = generate_hard_arithmetic(128, seed=999, exclude_keys=train_keys)
    wt = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="validation")
    prose = "\n".join([x for x in wt["text"] if len(x.strip()) > 40][:200])

    # ------------------------------------------------------------------
    # TRACK 1: Qwen2.5-1.5B-Instruct 60-Step GRPO AdamW Baseline (s=42, 43)
    # ------------------------------------------------------------------
    if "1" in args.tracks:
        model_id = "Qwen/Qwen2.5-1.5B-Instruct"
        done_1 = {(r["opt"], r["lr"], r["seed"], r["steps"]) for r in results["track1_qwen15b_60step_adamw"]}
        print(f"\n=== TRACK 1: {model_id} 60-Step GRPO AdamW Baseline (s=42, 43) ===", flush=True)
        tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        ref_m = AutoModelForCausalLM.from_pretrained(model_id, dtype=torch.bfloat16).to("cuda").eval()
        for p in ref_m.parameters():
            p.requires_grad_(False)
        ids = tok(prose, return_tensors="pt", truncation=False)["input_ids"][0]
        forget_ids = torch.stack([ids[i:i + 256] for i in range(0, min(len(ids) - 256, 32 * 256), 256)])
        base_acc, _ = eval_pass1(ref_m, tok, eval_items)
        base_nll = eval_forgetting_nll(ref_m, forget_ids)
        print(f"Base {model_id}: Pass@1={base_acc:.4f}, NLL={base_nll:.4f}", flush=True)

        for seed in (42, 43):
            if ("adamw", 1.0e-5, seed, 60) in done_1:
                continue
            print(f"\n--- Track 1: adamw lr=1.0e-5 steps=60 seed={seed} ---", flush=True)
            r = run_single_grpo(
                model_id,
                ref_m,
                tok,
                train_items,
                eval_items,
                forget_ids,
                base_acc,
                base_nll,
                opt_tag="adamw",
                lr=1.0e-5,
                seed=seed,
                steps=60,
                eval_steps=[15, 30, 45, 60],
                mb_pol=16,
                mb_ref=16,
                swap_ref_from_cpu=False,
            )
            results["track1_qwen15b_60step_adamw"].append(r)
            done_1.add(("adamw", 1.0e-5, seed, 60))
            print(
                f"  DONE adamw T=60 s={seed} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
                f"| KL3={r['kl_step3']:.4f} KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} "
                f"| opt={r['opt_ms_per_step']:.1f}ms | peak_vram={r['peak_vram_mb']:.0f}MB "
                f"| state_gpu={r['opt_state_mem']['total_gpu_mb']:.0f}MB",
                flush=True,
            )
            save_json(args.out, results)

        del ref_m
        gc.collect()
        torch.cuda.empty_cache()

    # ------------------------------------------------------------------
    # TRACK 2: 6.9B 64-Expert OLMoE Native GPU int8 Momentum Showcase (ZERO CPU offload!)
    # ------------------------------------------------------------------
    if "2" in args.tracks:
        moe_id = "allenai/OLMoE-1B-7B-0125-Instruct"
        done_2 = {(r["opt"], r["lr"], r["seed"], r["steps"]) for r in results["track2_olmoe_native_int8"]}
        print(f"\n=== TRACK 2: {moe_id} Native GPU int8 Momentum Showcase (ZERO CPU offload!) ===", flush=True)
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
        print(f"Base {moe_id}: Pass@1={base_acc_m:.4f}, NLL={base_nll_m:.4f}", flush=True)

        # Keep ref_model on CPU RAM during backward/opt.step() so peak_vram_mb directly proves
        # single-40GB-GPU feasibility (<40 GB) while ALL optimizer momentum stays 100% on GPU!
        ref_m = ref_m.to("cpu")
        gc.collect()
        torch.cuda.empty_cache()

        track2_schedule = [
            ("wavemuon_v41_as_i8", 5.0e-5, 42, 20),
            ("wavemuon_v41_i8",    5.0e-5, 42, 20),
            ("muon_i8",            5.0e-5, 42, 20),
        ]
        for opt_tag, lr, seed, n_steps in track2_schedule:
            if (opt_tag, lr, seed, n_steps) in done_2:
                continue
            print(f"\n--- Track 2 (OLMoE Native GPU int8): {opt_tag} lr={lr:.1e} steps={n_steps} s={seed} ---", flush=True)
            r = run_single_grpo(
                moe_id,
                ref_m,
                tok_m,
                train_items,
                eval_items,
                forget_m,
                base_acc_m,
                base_nll_m,
                opt_tag=opt_tag,
                lr=lr,
                seed=seed,
                steps=n_steps,
                eval_steps=[10, 20],
                mb_pol=4,
                mb_ref=8,
                swap_ref_from_cpu=True,
            )
            results["track2_olmoe_native_int8"].append(r)
            done_2.add((opt_tag, lr, seed, n_steps))
            sm = r["opt_state_mem"]
            print(
                f"  DONE {opt_tag:18s} | peak={r['peak_acc']:.4f} final={r['final_acc']:.4f} "
                f"| KL3={r['kl_step3']:.4f} KL15={r['mean_kl_last15']:.4f} | dNLL={r['nll_forgetting']:+.4f} "
                f"| opt={r['opt_ms_per_step']:.0f}ms | step={r['sec_per_step']:.2f}s "
                f"| peak_vram={r['peak_vram_mb']:.0f}MB (mom_gpu={sm['mom_gpu_mb']:.0f}MB, mom_cpu={sm['mom_cpu_mb']:.0f}MB) "
                f"| gs={r['gate_summary']}",
                flush=True,
            )
            save_json(args.out, results)

        del ref_m
        gc.collect()
        torch.cuda.empty_cache()

    print(f"\nALL SELECTED FINAL A100 TRACKS COMPLETE! Saved to {args.out}", flush=True)


if __name__ == "__main__":
    main()
