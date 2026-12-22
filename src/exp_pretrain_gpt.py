"""
Experiment A: Real Transformer LLM Pretraining on Colab GPU (bf16)
Compares AdamW, Muon (NS5), PolarExpress, Pion (High-Pass), BulkBoost, and WaveMuon
across TWO regimes on WikiText-103 (real English corpus, GPT-2 BPE tokenizer):
  Regime A1: Clean Large-Batch Pretraining (high SNR, B=32, seq_len=256 -> 8192 tok/step)
  Regime A2: Noisy Small-Batch Pretraining (low SNR, micro-batch B=2, seq_len=256 -> 512 tok/step)
Also measures exact optimizer step latency (ms/step), peak GPU VRAM, and per-layer
learned WaveMuon spectral gates (g_spike, g_mid, g_bulk)!
"""

import json
import math
import os
import sys
import time
from dataclasses import dataclass
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, "/content")
from wavemuon import HybridSpectralOptimizer


@dataclass
class GPTConfig:
    vocab_size: int = 50257
    seq_len: int = 256
    n_layer: int = 6
    n_head: int = 6
    n_embd: int = 384


class RMSNorm(nn.Module):
    def __init__(self, d, eps=1e-6):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(d))
        self.eps = eps

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight


class CausalSelfAttention(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.n_head = cfg.n_head
        self.head_dim = cfg.n_embd // cfg.n_head
        self.qkv = nn.Linear(cfg.n_embd, 3 * cfg.n_embd, bias=False)
        self.proj = nn.Linear(cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        B, T, C = x.shape
        q, k, v = self.qkv(x).split(C, dim=2)
        q = q.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        k = k.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        v = v.view(B, T, self.n_head, self.head_dim).transpose(1, 2)
        y = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        return self.proj(y.transpose(1, 2).contiguous().view(B, T, C))


class MLP(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.fc1 = nn.Linear(cfg.n_embd, 4 * cfg.n_embd, bias=False)
        self.fc2 = nn.Linear(4 * cfg.n_embd, cfg.n_embd, bias=False)

    def forward(self, x):
        return self.fc2(F.gelu(self.fc1(x)))


class Block(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.ln1 = RMSNorm(cfg.n_embd)
        self.attn = CausalSelfAttention(cfg)
        self.ln2 = RMSNorm(cfg.n_embd)
        self.mlp = MLP(cfg)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))
        x = x + self.mlp(self.ln2(x))
        return x


class MiniGPT(nn.Module):
    def __init__(self, cfg: GPTConfig):
        super().__init__()
        self.cfg = cfg
        self.wte = nn.Embedding(cfg.vocab_size, cfg.n_embd)
        self.wpe = nn.Embedding(cfg.seq_len, cfg.n_embd)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layer)])
        self.ln_f = RMSNorm(cfg.n_embd)
        self.lm_head = nn.Linear(cfg.n_embd, cfg.vocab_size, bias=False)
        self.lm_head.weight = self.wte.weight
        self.apply(self._init_weights)

    def _init_weights(self, m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, mean=0.0, std=0.02)

    def forward(self, idx, targets=None):
        B, T = idx.shape
        pos = torch.arange(0, T, device=idx.device)
        x = self.wte(idx) + self.wpe(pos)
        for blk in self.blocks:
            x = blk(x)
        logits = self.lm_head(self.ln_f(x))
        loss = F.cross_entropy(logits.view(-1, logits.size(-1)), targets.view(-1)) if targets is not None else None
        return logits, loss


def load_wikitext_tokens(cache_path="/content/wt103_tokens.pt"):
    if os.path.exists(cache_path):
        return torch.load(cache_path, weights_only=True)
    os.environ["HF_HUB_DISABLE_IMPLICIT_TOKEN"] = "1"
    from datasets import load_dataset
    import tiktoken
    enc = tiktoken.get_encoding("gpt2")
    print("Loading Salesforce/wikitext (wikitext-103-raw-v1)...", flush=True)
    ds = load_dataset("Salesforce/wikitext", "wikitext-103-raw-v1")
    # ~10M train tokens (plenty for 600 steps x 8K = 4.8M tokens without overfitting!)
    train_texts = [x for x in ds["train"]["text"][:180000] if x.strip()]
    val_texts = [x for x in ds["validation"]["text"] if x.strip()]
    train_ids = enc.encode_ordinary("\n".join(train_texts))
    val_ids = enc.encode_ordinary("\n".join(val_texts))
    data = {
        "train": torch.tensor(train_ids, dtype=torch.int32),
        "val": torch.tensor(val_ids, dtype=torch.int32),
    }
    torch.save(data, cache_path)
    print(f"Cached {len(train_ids):,} train tokens, {len(val_ids):,} val tokens.", flush=True)
    return data


def make_optimizer(model: MiniGPT, opt_name: str, lr: float, aux_lr: float, wd: float = 0.01, probe_every: int = 4):
    matrix_params = []
    aux_params = []
    seen = set()
    for name, p in model.named_parameters():
        if not p.requires_grad or id(p) in seen:
            continue
        seen.add(id(p))
        if p.ndim == 2 and "wte" not in name and "wpe" not in name and "lm_head" not in name:
            matrix_params.append(p)
        else:
            aux_params.append(p)

    if opt_name == "adamw":
        return torch.optim.AdamW(
            [{"params": matrix_params, "lr": lr, "weight_decay": wd},
             {"params": aux_params, "lr": aux_lr, "weight_decay": 0.0}],
            betas=(0.9, 0.95), eps=1e-8,
        )
    else:
        return HybridSpectralOptimizer(
            [
                {"params": matrix_params, "use_matrix": True, "lr": lr, "weight_decay": wd},
                {"params": aux_params, "use_matrix": False, "lr": aux_lr, "weight_decay": 0.0},
            ],
            mode=opt_name,
            momentum=0.95,
            nesterov=True,
            rms_scale="moonlight",
            probe_every=probe_every,
            ema_decay=0.95,
            c0=1.0,
            bf16=True,
        )


@torch.no_grad()
def evaluate(model, val_tokens, seq_len=128, n_batches=16, batch_size=32, device="cuda"):
    model.eval()
    amp_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    losses = []
    max_start = len(val_tokens) - seq_len - 1
    step = max(1, max_start // (n_batches * batch_size))
    for i in range(n_batches):
        starts = [((i * batch_size + j) * step) % max_start for j in range(batch_size)]
        x = torch.stack([val_tokens[s:s + seq_len] for s in starts]).long().to(device)
        y = torch.stack([val_tokens[s + 1:s + seq_len + 1] for s in starts]).long().to(device)
        with torch.amp.autocast("cuda", dtype=amp_dtype):
            _, loss = model(x, y)
        losses.append(loss.item())
    model.train()
    return sum(losses) / len(losses)


def run_pretrain(
    opt_name: str,
    lr: float,
    aux_lr: float,
    train_tokens: torch.Tensor,
    val_tokens: torch.Tensor,
    steps: int = 350,
    batch_size: int = 16,
    grad_accum: int = 1,
    seq_len: int = 256,
    seed: int = 42,
    probe_every: int = 4,
    label_noise_prob: float = 0.0,
):
    device = "cuda"
    use_bf16 = torch.cuda.is_bf16_supported()
    amp_dtype = torch.bfloat16 if use_bf16 else torch.float16
    scaler = torch.amp.GradScaler("cuda", enabled=(not use_bf16))

    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    cfg = GPTConfig(seq_len=seq_len)
    model = MiniGPT(cfg).to(device)
    opt = make_optimizer(model, opt_name, lr, aux_lr, wd=0.01, probe_every=probe_every)

    gen = torch.Generator().manual_seed(seed + 1000)
    max_start = len(train_tokens) - seq_len - 1
    warmup = max(20, steps // 10)

    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    opt_time_total = 0.0
    val_history = []
    gate_history = []

    for step in range(1, steps + 1):
        if step <= warmup:
            lr_mult = step / warmup
        else:
            prog = (step - warmup) / max(1, steps - warmup)
            lr_mult = 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * prog))
        opt.param_groups[0]["lr"] = lr * lr_mult
        opt.param_groups[1]["lr"] = aux_lr * lr_mult

        opt.zero_grad(set_to_none=True)
        for _ in range(grad_accum):
            starts = torch.randint(0, max_start, (batch_size,), generator=gen)
            x = torch.stack([train_tokens[s:s + seq_len] for s in starts]).long().to(device)
            y = torch.stack([train_tokens[s + 1:s + seq_len + 1] for s in starts]).long().to(device)
            if label_noise_prob > 0.0:
                mask = torch.rand(y.shape, generator=gen).to(device) < label_noise_prob
                rand_tok = torch.randint(0, cfg.vocab_size, y.shape, generator=gen).to(device)
                y = torch.where(mask, rand_tok, y)

            with torch.amp.autocast("cuda", dtype=amp_dtype):
                _, loss = model(x, y)
                loss = loss / grad_accum
            scaler.scale(loss).backward()

        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)

        torch.cuda.synchronize()
        ts = time.perf_counter()
        scaler.step(opt)
        scaler.update()
        torch.cuda.synchronize()
        opt_time_total += time.perf_counter() - ts

        if step in [steps // 4, steps // 2, (3 * steps) // 4, steps]:
            vl = evaluate(model, val_tokens, seq_len=seq_len, device=device)
            val_history.append((step, round(vl, 5)))
            if isinstance(opt, HybridSpectralOptimizer) and opt_name == "wavemuon":
                gs = opt.get_gate_summary()
                gate_history.append((step, [round(v, 3) for v in gs["mean"]]))

    torch.cuda.synchronize()
    total_time = time.perf_counter() - t0
    peak_mb = torch.cuda.max_memory_allocated() / (1024 ** 2)
    final_val = val_history[-1][1]
    ms_per_step = 1000.0 * total_time / steps
    opt_ms = 1000.0 * opt_time_total / steps

    # Collect per-layer gate breakdown at end if WaveMuon
    layer_gates = {}
    if opt_name == "wavemuon":
        for name, p in model.named_parameters():
            st = opt.state.get(p, {})
            if "g" in st:
                layer_gates[name] = [round(v, 3) for v in st["g"]]

    del model, opt, scaler
    torch.cuda.empty_cache()

    return {
        "opt": opt_name,
        "lr": lr,
        "final_val_loss": final_val,
        "val_ppl": round(math.exp(min(final_val, 20.0)), 2),
        "val_history": val_history,
        "ms_per_step": round(ms_per_step, 2),
        "opt_ms_per_step": round(opt_ms, 2),
        "peak_vram_mb": round(peak_mb, 1),
        "gate_history": gate_history,
        "layer_gates": layer_gates,
    }


def main():
    print("GPU:", torch.cuda.get_device_name(0), "VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1e9, 1))
    data = load_wikitext_tokens()
    train_tok, val_tok = data["train"], data["val"]

    results = {"gpu": torch.cuda.get_device_name(0), "A1_clean_large_batch": {}, "A2_noisy_small_batch": {}}

    # =========================================================================
    # REGIME A1: Clean Large-Batch LLM Pretraining (30M GPT, B=32, T=128 -> 4096 tok/step, 240 steps)
    # =========================================================================
    print("\n" + "=" * 90)
    print("REGIME A1: CLEAN LARGE-BATCH TRANSFORMER PRETRAINING (30M GPT, 4096 tok/step, 240 steps)")
    print("=" * 90, flush=True)
    a1_configs = {
        "adamw":         [1.5e-3, 3e-3],
        "muon":          [4e-3, 8e-3],
        "polar_express": [4e-3, 8e-3],
        "pion":          [6e-3, 1.2e-2],
        "bulkboost":     [4e-3],
        "stm_below":     [4e-3, 8e-3],
        "stm_above":     [4e-3, 8e-3],
        "wavemuon":      [4e-3, 8e-3],
    }
    for opt_name, lrs in a1_configs.items():
        best_r = None
        all_runs = []
        for lr in lrs:
            aux_lr = lr if opt_name == "adamw" else 2e-3
            r = run_pretrain(opt_name, lr, aux_lr, train_tok, val_tok, steps=240, batch_size=32, grad_accum=1, seq_len=128, seed=42)
            all_runs.append(r)
            if best_r is None or r["final_val_loss"] < best_r["final_val_loss"]:
                best_r = r
            print(f"  [A1] {opt_name:14s} lr={lr:.1e} | val_loss={r['final_val_loss']:.4f} (ppl={r['val_ppl']:6.2f}) | {r['ms_per_step']:5.1f}ms/step (opt={r['opt_ms_per_step']:4.1f}ms) | VRAM={r['peak_vram_mb']:.0f}MB"
                  + (f" | gates={r['gate_history'][-1][1]}" if r['gate_history'] else ""), flush=True)
        results["A1_clean_large_batch"][opt_name] = {"best": best_r, "all": all_runs}
        with open("/content/exp_a_pretrain_results.json", "w") as f:
            json.dump(results, f, indent=2)

    # =========================================================================
    # REGIME A2: Noisy Small-Batch Pretraining (B=2, T=128 + 25% label noise, 400 steps)
    # Simulates severe low-SNR / heavy-tailed stochastic gradient regime!
    # =========================================================================
    print("\n" + "=" * 90)
    print("REGIME A2: NOISY SMALL-BATCH PRETRAINING (B=2, T=128, 25% label noise, 400 steps)")
    print("=" * 90, flush=True)
    a2_configs = {
        "adamw":         [5e-4, 1.5e-3],
        "muon":          [1.5e-3, 4e-3],
        "polar_express": [1.5e-3, 4e-3],
        "pion":          [2e-3, 6e-3],
        "bulkboost":     [1.5e-3],
        "stm_below":     [1.5e-3, 4e-3],
        "stm_above":     [1.5e-3, 4e-3],
        "wavemuon":      [1.5e-3, 4e-3],
    }
    for opt_name, lrs in a2_configs.items():
        best_r = None
        all_runs = []
        for lr in lrs:
            aux_lr = lr if opt_name == "adamw" else 8e-4
            r = run_pretrain(opt_name, lr, aux_lr, train_tok, val_tok, steps=400, batch_size=2, grad_accum=1, seq_len=128, seed=42, label_noise_prob=0.25)
            all_runs.append(r)
            if best_r is None or r["final_val_loss"] < best_r["final_val_loss"]:
                best_r = r
            print(f"  [A2] {opt_name:14s} lr={lr:.1e} | val_loss={r['final_val_loss']:.4f} (ppl={r['val_ppl']:6.2f}) | {r['ms_per_step']:5.1f}ms/step (opt={r['opt_ms_per_step']:4.1f}ms)"
                  + (f" | gates={r['gate_history'][-1][1]}" if r['gate_history'] else ""), flush=True)
        results["A2_noisy_small_batch"][opt_name] = {"best": best_r, "all": all_runs}
        with open("/content/exp_a_pretrain_results.json", "w") as f:
            json.dump(results, f, indent=2)

    with open("/content/exp_a_pretrain_results.json", "w") as f:
        json.dump(results, f, indent=2)
    print("\nSaved /content/exp_a_pretrain_results.json successfully!", flush=True)


if __name__ == "__main__":
    main()
