"""
WaveMuon v2 Experiment A: Multi-Seed (3 Seeds) 30M GPT Pretraining + MoE Auto-Sleep Benchmark.

Directly compares v1 vs v2 on GPU (L4 / A100 / G4 / H100, native bf16):
  1. Speed parity: WaveMuon v2 (zero-extra-matmul + column-sketch) vs Vanilla Muon (NS5) vs v1
  2. Clean A1 Large-Batch Pretraining: tests whether Detrended Variance + Confidence Redistribution
     closes/beats the v1 0.038-nat gap to Vanilla Muon across 3 seeds!
  3. Noisy Small-Batch Pretraining (A2): tests whether v2 preserves #1 noise robustness across 3 seeds!
  4. Per-Head Attention Gating (`WaveMuon.from_model(model, per_head=True)`) on 30M GPT!
  5. Real GPU 16-Expert Sparse Top-2 MoE Transformer benchmark measuring `per_expert=True`
     zero-grad fast-skip + Auto-Sleep NS skip rate & optimizer speedup!
"""

import os

os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import json
import math
import sys
import time
from typing import Dict, List

import torch
import torch.nn as nn
import torch.nn.functional as F

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
if SCRIPT_DIR not in sys.path:
    sys.path.insert(0, SCRIPT_DIR)
if "/content" not in sys.path:
    sys.path.insert(0, "/content")

from wavemuon import HybridSpectralOptimizer, WaveMuon


# =============================================================================
# 1. 30M GPT Architecture (exact match to v1 Experiment A + model.config)
# =============================================================================

class GPTConfig:
    def __init__(self, vocab_size=50257, d_model=384, n_head=6, n_layer=6, seq_len=128):
        self.vocab_size = vocab_size
        self.d_model = d_model
        self.num_attention_heads = n_head
        self.num_key_value_heads = n_head
        self.n_head = n_head
        self.n_layer = n_layer
        self.seq_len = seq_len


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        assert d_model % n_head == 0
        self.n_head = n_head
        self.d_head = d_model // n_head
        self.qkv = nn.Linear(d_model, 3 * d_model, bias=False)
        self.proj = nn.Linear(d_model, d_model, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_head, self.d_head)
        q, k, v = qkv.unbind(dim=2)
        q, k, v = q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, d_model: int):
        super().__init__()
        self.fc1 = nn.Linear(d_model, 4 * d_model, bias=False)
        self.fc2 = nn.Linear(4 * d_model, d_model, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, d_model: int, n_head: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model)
        self.attn = CausalSelfAttention(d_model, n_head)
        self.ln2 = nn.LayerNorm(d_model)
        self.mlp = MLP(d_model)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, vocab_size=50257, d_model=384, n_head=6, n_layer=6, seq_len=128):
        super().__init__()
        self.config = GPTConfig(vocab_size, d_model, n_head, n_layer, seq_len)
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([Block(d_model, n_head) for _ in range(n_layer)])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = None
        if targets is not None:
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1))
        return logits, loss


# =============================================================================
# 2. 16-Expert Sparse Top-2 MoE Block (for real GPU MoE Auto-Sleep benchmark)
# =============================================================================

class SparseMoELayer(nn.Module):
    def __init__(self, d_model: int, d_ff: int, num_experts: int = 16, top_k: int = 2):
        super().__init__()
        self.num_experts = num_experts
        self.top_k = top_k
        self.router = nn.Linear(d_model, num_experts, bias=False)
        self.experts = nn.ModuleList([
            nn.Sequential(
                nn.Linear(d_model, d_ff, bias=False),
                nn.GELU(),
                nn.Linear(d_ff, d_model, bias=False),
            )
            for _ in range(num_experts)
        ])

    def forward(self, x):
        B, T, C = x.shape
        flat = x.view(-1, C)
        logits = self.router(flat)
        probs = F.softmax(logits, dim=-1)
        topk_vals, topk_idx = torch.topk(probs, self.top_k, dim=-1)
        topk_vals = topk_vals / topk_vals.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        out = torch.zeros_like(flat)
        for e_id, expert in enumerate(self.experts):
            mask = (topk_idx == e_id)
            if not mask.any():
                continue
            tok_idx, k_slot = mask.nonzero(as_tuple=True)
            w = topk_vals[tok_idx, k_slot].unsqueeze(-1)
            out.index_add_(0, tok_idx, (expert(flat[tok_idx]) * w).to(out.dtype))
        return out.view(B, T, C)


class MiniMoEGPT(nn.Module):
    def __init__(self, vocab_size=50257, d_model=256, n_head=4, n_layer=4, num_experts=16, seq_len=128):
        super().__init__()
        self.config = GPTConfig(vocab_size, d_model, n_head, n_layer, seq_len)
        self.wte = nn.Embedding(vocab_size, d_model)
        self.wpe = nn.Embedding(seq_len, d_model)
        self.blocks = nn.ModuleList([
            nn.ModuleDict({
                "ln1": nn.LayerNorm(d_model),
                "attn": CausalSelfAttention(d_model, n_head),
                "ln2": nn.LayerNorm(d_model),
                "moe": SparseMoELayer(d_model, d_model * 2, num_experts=num_experts, top_k=2),
            })
            for _ in range(n_layer)
        ])
        self.ln_f = nn.LayerNorm(d_model)
        self.lm_head = nn.Linear(d_model, vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, (nn.Linear, nn.Embedding)):
            nn.init.normal_(m.weight, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for b in self.blocks:
            x = x + b["attn"](b["ln1"](x))
            x = x + b["moe"](b["ln2"](x))
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


# =============================================================================
# 3. Data & Training Utilities
# =============================================================================

def load_wikitext_tokens(cache_path="/content/wt103_tokens.pt"):
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=True)
    import tiktoken
    from datasets import load_dataset
    enc = tiktoken.get_encoding("gpt2")
    print("Tokenizing WikiText-103 subset...", flush=True)
    ds_tr = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="train[:20000]")
    ds_va = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1", split="validation")
    tr_ids = enc.encode_ordinary("\n".join(x for x in ds_tr["text"] if len(x) > 20))
    va_ids = enc.encode_ordinary("\n".join(x for x in ds_va["text"] if len(x) > 20))
    obj = {"train": torch.tensor(tr_ids, dtype=torch.long), "val": torch.tensor(va_ids, dtype=torch.long)}
    torch.save(obj, cache_path)
    return obj


def get_batch(tokens, batch_size, seq_len, rng, device):
    ix = torch.randint(0, len(tokens) - seq_len - 1, (batch_size,), generator=rng)
    x = torch.stack([tokens[i:i + seq_len] for i in ix]).to(device)
    y = torch.stack([tokens[i + 1:i + 1 + seq_len] for i in ix]).to(device)
    return x, y


@torch.no_grad()
def eval_val_loss(model, val_tokens, seq_len, device, n_batches=24, batch_size=32):
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    rng = torch.Generator().manual_seed(9999)
    losses = []
    for _ in range(n_batches):
        x, y = get_batch(val_tokens, batch_size, seq_len, rng, device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def make_optimizer(model, opt_tag: str, lr: float):
    if opt_tag == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=lr, betas=(0.9, 0.95), weight_decay=0.01)
    elif opt_tag == "wavemuon_v2_ph":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=min(lr * 0.25, 1.5e-3),
            weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=True, per_expert=True, sketch_cols=64, detrend=True, redist_max=1.25,
        )
    elif opt_tag == "wavemuon_v2":
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=min(lr * 0.25, 1.5e-3),
            weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=False, per_expert=True, sketch_cols=64, detrend=True, redist_max=1.25,
        )
    else:
        # muon or wavemuon_v1
        return WaveMuon.from_model(
            model, lr=lr, aux_lr=min(lr * 0.25, 1.5e-3),
            weight_decay=0.01, momentum=0.95, nesterov=True,
            per_head=False, per_expert=False, mode=opt_tag,
        )


def run_gpt_seed(tokens, opt_tag: str, lr: float, regime: str, seed: int, device: str = "cuda"):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    model = MiniGPT().to(device)
    opt = make_optimizer(model, opt_tag, lr)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    if regime == "A1_clean":
        steps, batch_size, noise_p = 240, 32, 0.0
    else:
        steps, batch_size, noise_p = 400, 2, 0.25

    data_rng = torch.Generator().manual_seed(seed * 1000 + 7)
    noise_rng = torch.Generator(device=device).manual_seed(seed * 1000 + 13)
    torch.cuda.reset_peak_memory_stats()

    step_times, opt_times = [], []
    for step in range(1, steps + 1):
        # Cosine LR decay with 15-step warmup
        if step <= 15:
            lr_mul = step / 15.0
        else:
            prog = (step - 15) / max(1, steps - 15)
            lr_mul = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        for g in opt.param_groups:
            base_lr = g.setdefault("base_lr", g["lr"])
            g["lr"] = base_lr * lr_mul

        x, y = get_batch(tokens["train"], batch_size, 128, data_rng, device)
        if noise_p > 0.0:
            corrupt = torch.rand(y.shape, device=device, generator=noise_rng) < noise_p
            rand_tok = torch.randint(0, 50257, y.shape, device=device, generator=noise_rng)
            y = torch.where(corrupt, rand_tok, y)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        opt.zero_grad(set_to_none=True)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _, loss = model(x, y)
        if use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.cuda.synchronize()
            t_opt = time.perf_counter()
            scaler.step(opt)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            torch.cuda.synchronize()
            t_opt = time.perf_counter()
            opt.step()
        torch.cuda.synchronize()
        t1 = time.perf_counter()
        if step > 10:
            step_times.append((t1 - t0) * 1000.0)
            opt_times.append((t1 - t_opt) * 1000.0)

    val_loss = eval_val_loss(model, tokens["val"], 128, device)
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    gate_summary = opt.get_gate_summary() if isinstance(opt, HybridSpectralOptimizer) else {}

    del model, opt
    torch.cuda.empty_cache()

    return {
        "opt": opt_tag,
        "regime": regime,
        "seed": seed,
        "lr": lr,
        "val_loss": round(val_loss, 5),
        "val_ppl": round(math.exp(val_loss), 2),
        "ms_per_step": round(sum(step_times) / len(step_times), 2),
        "opt_ms_per_step": round(sum(opt_times) / len(opt_times), 2),
        "peak_vram_mb": round(peak_mb, 1),
        "gate_summary": gate_summary,
    }


def run_moe_gpu_benchmark(tokens, device="cuda"):
    """Real GPU 16-Expert Top-2 Sparse MoE benchmark validating per_expert Auto-Sleep & speedup."""
    print("\n=== REAL GPU 16-EXPERT SPARSE MoE BENCHMARK (Noisy Small-Batch B=2, 25% Label Noise) ===", flush=True)
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    use_scaler = (amp_dtype == torch.float16)
    out = {}
    for tag, lr, pe in [
        ("muon", 0.002, False),
        ("wavemuon_v2_nosleep", 0.002, False),
        ("wavemuon_v2_autosleep", 0.002, True),
    ]:
        torch.manual_seed(42)
        torch.cuda.manual_seed_all(42)
        model = MiniMoEGPT(num_experts=16).to(device)
        if tag == "muon":
            opt = WaveMuon.from_model(model, lr=lr, aux_lr=5e-4, per_head=False, per_expert=False, mode="muon")
        else:
            opt = WaveMuon.from_model(
                model, lr=lr, aux_lr=5e-4, per_head=True, per_expert=pe,
                sketch_cols=64, detrend=True, redist_max=1.25,
                sleep_thresh=0.05, sleep_patience=3, sleep_probe_every=4,
            )
        scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        data_rng = torch.Generator().manual_seed(77)
        noise_rng = torch.Generator(device=device).manual_seed(88)
        opt_times = []
        steps = 200
        for step in range(1, steps + 1):
            x, y = get_batch(tokens["train"], 2, 128, data_rng, device)
            corrupt = torch.rand(y.shape, device=device, generator=noise_rng) < 0.25
            rand_tok = torch.randint(0, 50257, y.shape, device=device, generator=noise_rng)
            y = torch.where(corrupt, rand_tok, y)
            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, y)
            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                scaler.step(opt)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                opt.step()
            torch.cuda.synchronize()
            if step > 10:
                opt_times.append((time.perf_counter() - t0) * 1000.0)
        val_loss = eval_val_loss(model, tokens["val"], 128, device)
        gs = opt.get_gate_summary()
        out[tag] = {
            "val_loss": round(val_loss, 5),
            "opt_ms_per_step": round(sum(opt_times) / len(opt_times), 2),
            "gate_summary": gs,
        }
        print(f"  MoE {tag:22s}: val_loss={val_loss:.5f} | opt={out[tag]['opt_ms_per_step']:.1f}ms | stats={gs}", flush=True)
        del model, opt
        torch.cuda.empty_cache()
    return out


def main():
    gpu_name = torch.cuda.get_device_name(0)
    bf16_ok = torch.cuda.is_bf16_supported()
    print(f"GPU: {gpu_name} | bf16: {bf16_ok}", flush=True)
    tokens = load_wikitext_tokens()

    seeds = [42, 43, 44]
    a1_configs = [
        ("adamw",          0.0015),
        ("muon",           0.0080),
        ("wavemuon_v1",    0.0080),
        ("wavemuon_v2",    0.0080),
        ("wavemuon_v2_ph", 0.0080),
    ]
    a2_configs = [
        ("adamw",          0.0005),
        ("muon",           0.0015),
        ("wavemuon_v1",    0.0015),
        ("wavemuon_v2",    0.0015),
        ("wavemuon_v2_ph", 0.0015),
    ]

    results = {"gpu": gpu_name, "bf16": bf16_ok, "seeds": seeds, "A1_clean": [], "A2_noisy": {}, "moe_16exp": {}}

    for regime, cfgs in [("A1_clean", a1_configs), ("A2_noisy", a2_configs)]:
        print(f"\n=== {regime} (3 Seeds: {seeds}) ===", flush=True)
        runs = []
        for opt_tag, lr in cfgs:
            seed_losses, seed_opt_ms = [], []
            for s in seeds:
                r = run_gpt_seed(tokens, opt_tag, lr, regime, s)
                runs.append(r)
                seed_losses.append(r["val_loss"])
                seed_opt_ms.append(r["opt_ms_per_step"])
            mean_l = sum(seed_losses) / len(seed_losses)
            std_l = (sum((x - mean_l) ** 2 for x in seed_losses) / max(1, len(seed_losses) - 1)) ** 0.5
            mean_ms = sum(seed_opt_ms) / len(seed_opt_ms)
            print(f"  {opt_tag:16s} (lr={lr:.4f}): val_loss={mean_l:.5f} +/- {std_l:.5f} | opt={mean_ms:.2f}ms/step", flush=True)
        results[regime] = runs
        with open("/content/exp_v2_pretrain_results.json", "w") as f:
            json.dump(results, f, indent=2)

    results["moe_16exp"] = run_moe_gpu_benchmark(tokens)
    with open("/content/exp_v2_pretrain_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved /content/exp_v2_pretrain_results.json successfully!", flush=True)


if __name__ == "__main__":
    main()
