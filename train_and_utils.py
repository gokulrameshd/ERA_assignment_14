"""
train_and_utils.py

Requirements:
  - PyTorch (1.13+ recommended)
  - pyyaml (for config loader)
  - Optional: flash-attn (pip install flash-attn) to enable FlashAttention fast path

This module:
 - Loads config via SmolLMConfigLoader.load(...)
 - Builds model SmolLM(cfg)
 - Provides training loop with gradient accumulation, AMP, scheduler
 - Checkpoint save/load utilities
 - Sampling (generate) function with greedy | top-k | top-p
 - Tries to use FlashAttention if installed; otherwise uses default attention
"""

import os
import time
import math
import random
from typing import Optional, Callable, Dict, Any

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torch.optim import AdamW
from torch.cuda.amp import autocast, GradScaler

# Import your existing modules
from config_loader import SmolLMConfigLoader
from model import SmolLM
from data_loader import DataLoaderLite
import tiktoken 
# ---- Attempt FlashAttention integration ----
# We only enable it if the package is installed. The SmolLM code must be
# written to accept a boolean `use_flash_attention` and swap MHA implementation.
USE_FLASH = False
try:
    # flash-attn v2 provides a module interface or ops. We attempt a safe import.
    # Note: API differs between versions; this is a best-effort attempt.
    # If available, we will let user know and the model builder can use it.
    import flash_attn  # type: ignore
    from flash_attn.modules.mha import MHA as FlashMHA  # try v2 style
    USE_FLASH = True
    print("[Info] flash-attn available — FlashAttention path will be used where supported.")
except Exception:
    try:
        # alternative import path (older versions)
        from flash_attn.flash_attn_interface import flash_attn  # type: ignore
        USE_FLASH = True
        print("[Info] flash-attn available (legacy interface).")
    except Exception:
        print("[Info] flash-attn not installed — using fallback attention (works fine).")
        USE_FLASH = False


# ---------------------------
# Dataset placeholder
# ---------------------------
class SimpleLMTextDataset(Dataset):
    """
    Minimal dataset that returns chunks of token IDs.
    Replace with your real dataset loader which returns contiguous token blocks.
    """

    def __init__(self, data_tensor: torch.LongTensor, seq_len: int):
        # data_tensor: 1D tokens LongTensor
        assert data_tensor.ndim == 1
        self.data = data_tensor
        self.seq_len = seq_len

    def __len__(self):
        return max(0, (self.data.size(0) - 1) // self.seq_len)

    def __getitem__(self, idx):
        start = idx * self.seq_len
        x = self.data[start:start + self.seq_len]
        y = self.data[start + 1:start + 1 + self.seq_len]
        return x.contiguous(), y.contiguous()


# ---------------------------
# Checkpoint utilities
# ---------------------------
def save_checkpoint(path: str,
                    model: nn.Module,
                    optimizer: torch.optim.Optimizer,
                    scheduler: Optional[Any],
                    scaler: Optional[GradScaler],
                    step: int,
                    config: Any):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    ckpt = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "step": step,
        "config": config,
    }
    if scheduler is not None:
        try:
            ckpt["scheduler_state_dict"] = scheduler.state_dict()
        except Exception:
            pass
    if scaler is not None:
        ckpt["scaler_state_dict"] = scaler.state_dict()
    # Save RNG states for reproducibility
    ckpt["rng_state_cpu"] = torch.get_rng_state()
    if torch.cuda.is_available():
        ckpt["rng_state_cuda"] = torch.cuda.get_rng_state_all()
    torch.save(ckpt, path)
    print(f"[Checkpoint] saved -> {path}")


def load_checkpoint(path: str,
                    model: nn.Module,
                    optimizer: Optional[torch.optim.Optimizer] = None,
                    scheduler: Optional[Any] = None,
                    scaler: Optional[GradScaler] = None,
                    map_location=None) -> Dict[str, Any]:
    map_location = map_location or ("cuda" if torch.cuda.is_available() else "cpu")
    # Fix: Set weights_only=False to allow loading custom config objects
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model_state_dict"], strict=False)
    if optimizer is not None and "optimizer_state_dict" in ckpt:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scheduler is not None and "scheduler_state_dict" in ckpt:
        try:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        except Exception:
            print("[Warning] scheduler state could not be loaded exactly.")
    if scaler is not None and "scaler_state_dict" in ckpt:
        scaler.load_state_dict(ckpt["scaler_state_dict"])

    # restore RNGs (optional) - with error handling
    if "rng_state_cpu" in ckpt:
        try:
            rng_state = ckpt["rng_state_cpu"]
            # Ensure it's a ByteTensor on CPU
            if not isinstance(rng_state, torch.ByteTensor):
                rng_state = rng_state.to(torch.uint8).cpu()
            torch.set_rng_state(rng_state)
        except Exception as e:
            print(f"[Warning] Could not restore CPU RNG state: {e}")
    
    if torch.cuda.is_available() and "rng_state_cuda" in ckpt:
        try:
            torch.cuda.set_rng_state_all(ckpt["rng_state_cuda"])
        except Exception as e:
            print(f"[Warning] Could not restore CUDA RNG state: {e}")

    print(f"[Checkpoint] loaded -> {path} (step={ckpt.get('step','?')})")
    return ckpt


# ---------------------------
# Sampling / Generation
# ---------------------------

@torch.no_grad()
def generate(model: nn.Module,
             tokenizer_fn: Callable[[torch.LongTensor], str],
             seed_ids: torch.LongTensor,
             max_new_tokens: int = 128,
             temperature: float = 1.0,
             top_k: int = 0,
             top_p: float = 0.0,
             repetition_penalty: float = 1.0,
             eos_token_id: Optional[int] = None,
             device: Optional[torch.device] = None) -> torch.LongTensor:
    """
    Autoregressive generation using naive loop (recomputes full forward each step).
    - tokenizer_fn: function taking token ids -> string (for convenience)
    - seed_ids: LongTensor of shape (B, S)
    - repetition_penalty: >1.0 penalizes repeated tokens (e.g., 1.2)
    """
    device = device or next(model.parameters()).device
    model.eval()
    bsz = seed_ids.shape[0]
    cur = seed_ids.to(device)
    
    # Track generated tokens for repetition penalty
    generated_tokens = cur.clone()
    
    # Get vocab_size from model
    vocab_size = model.lm_head.out_features if hasattr(model.lm_head, 'out_features') else model.lm_head.weight.shape[0]

    for _ in range(max_new_tokens):
        # Handle model output (could be logits or (logits, cache))
        output = model(cur)
        if isinstance(output, tuple):
            logits = output[0]  # Extract logits from tuple
        else:
            logits = output
        
        logits = logits[:, -1, :]  # last token logits [B, V]
        
        # Clamp logits to vocab_size to prevent out-of-bounds
        logits = logits[:, :vocab_size]
        
        # Apply repetition penalty
        if repetition_penalty != 1.0:
            unique_tokens = generated_tokens[0].unique()
            # Filter out invalid token IDs
            valid_tokens = unique_tokens[(unique_tokens >= 0) & (unique_tokens < vocab_size)]
            for token_id in valid_tokens:
                token_id_int = token_id.item()
                if logits[0, token_id_int] > 0:
                    logits[0, token_id_int] /= repetition_penalty
                else:
                    logits[0, token_id_int] *= repetition_penalty
        
        logits = logits / max(temperature, 1e-8)

        # Replace NaN and Inf with large negative values
        logits = torch.where(torch.isfinite(logits), logits, torch.full_like(logits, -1e10))

        # Top-k
        if top_k > 0:
            topk_vals, _ = torch.topk(logits, min(top_k, vocab_size), dim=-1)
            min_topk = topk_vals[:, -1].unsqueeze(-1)
            logits = torch.where(logits < min_topk, torch.full_like(logits, -float("Inf")), logits)

        # Top-p (nucleus)
        if 0.0 < top_p < 1.0:
            sorted_logits, sorted_idx = torch.sort(logits, descending=True, dim=-1)
            cumulative_probs = torch.softmax(sorted_logits, dim=-1).cumsum(dim=-1)
            cutoff = cumulative_probs > top_p
            # mask tokens beyond cutoff
            sorted_logits[cutoff] = -float("Inf")
            # unsort back
            logits = torch.empty_like(logits).scatter_(1, sorted_idx, sorted_logits)

        # Replace Inf with large negative value before softmax
        logits = torch.where(torch.isfinite(logits), logits, torch.full_like(logits, -1e10))
        
        probs = torch.softmax(logits, dim=-1)
        
        # Replace NaN/Inf in probabilities with uniform distribution as fallback
        if torch.any(~torch.isfinite(probs)) or torch.any(probs < 0):
            # Fallback: use uniform distribution over valid tokens
            probs = torch.ones_like(probs) / vocab_size
        
        # Ensure probabilities sum to 1 and are non-negative
        probs = torch.clamp(probs, min=1e-10, max=1.0)  # Use small epsilon instead of 0
        probs = probs / probs.sum(dim=-1, keepdim=True)  # Renormalize
        
        # Final check: ensure no NaN/Inf before multinomial
        if torch.any(~torch.isfinite(probs)) or torch.any(probs < 0):
            # Last resort: uniform distribution
            probs = torch.ones_like(probs) / vocab_size
        
        # Ensure at least one token has non-zero probability
        if probs.sum() < 1e-6:
            probs = torch.ones_like(probs) / vocab_size
        
        next_token = torch.multinomial(probs, num_samples=1)  # [B,1]
        
        # Clamp next_token to valid range
        next_token = torch.clamp(next_token, min=0, max=vocab_size - 1)
        
        cur = torch.cat([cur, next_token], dim=1)
        generated_tokens = torch.cat([generated_tokens, next_token], dim=1)

        if eos_token_id is not None:
            if (next_token == eos_token_id).all():
                break

    return cur  # returns full sequences including seeds and generated tokens
# ---------------------------
# Training Loop
# ---------------------------
def train_loop(cfg_path: str,
               train_data_tensor: torch.LongTensor,
               valid_data_tensor: Optional[torch.LongTensor] = None,
               output_dir: str = "./checkpoints",
               num_steps: Optional[int] = None,
               pretrained_checkpoint: Optional[str] = None):
    """
    Main training routine.

    Args:
      cfg_path: path to YAML config (smollm_135m.yaml)
      train_data_tensor: 1D LongTensor of token ids (concatenated corpus)
      valid_data_tensor: optional validation tensor
      output_dir: where to save checkpoints
      num_steps: optional override for total steps
      pretrained_checkpoint: optional path to pretrained checkpoint
    """
    # Load config
    cfg = SmolLMConfigLoader.load(cfg_path)
    model_cfg = cfg.model

    # Build model with option to enable flash attention path (if supported)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Device: {device}")
    # Around line 253, after model creation:
    model = SmolLM(cfg)
    model.to(device)

    # Debug: Check model output
    model.eval()
    with torch.no_grad():
        test_input = torch.randint(0, cfg.model.vocab_size, (1, 10)).to(device)
        test_output = model(test_input)
        if isinstance(test_output, tuple):
            print(f"[Debug] Model returns tuple: logits shape {test_output[0].shape}, cache type {type(test_output[1])}")
            print(f"[Debug] Vocab size from logits: {test_output[0].shape[-1]}")
        else:
            print(f"[Debug] Model returns logits: shape {test_output.shape}")
            print(f"[Debug] Vocab size from logits: {test_output.shape[-1]}")
        print(f"[Debug] Config vocab_size: {cfg.model.vocab_size}")
    model.train()

    # # Add: Clear cache before training
    # if device == "cuda":
    #     torch.cuda.empty_cache()
    #     torch.cuda.reset_peak_memory_stats()
    #     print(f"GPU Memory allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
    #     print(f"GPU Memory reserved: {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

    # # Around line 329, update the training loop:
    # with autocast(enabled=(device == "cuda"), dtype=torch.bfloat16 if cfg.training.dtype == "bf16" else torch.float16):
    #     logits = model(xb)  # [B, S, V]
    #     loss = ce(logits.view(-1, logits.size(-1)), yb.view(-1))

    # scaler.scale(loss / grad_accum).backward()

    # if (step + 1) % grad_accum == 0:
    #     scaler.unscale_(optimizer)
    #     torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clipping)
    #     scaler.step(optimizer)
    #     scaler.update()
    #     optimizer.zero_grad(set_to_none=True)  # CHANGED: set_to_none=True saves memory
    #     scheduler.step()
        
    #     # CRITICAL: Clear cache after optimizer step
    #     if device == "cuda":
    #         torch.cuda.empty_cache()

    # running_loss += loss.item()
    # step += 1

    # # Delete tensors to free memory
    # del logits, loss
    # if device == "cuda":
    #     torch.cuda.empty_cache()



    # Initialize tokenizer for generation samples
    enc = tiktoken.get_encoding('gpt2')  

    # Optimizer and scheduler
    opt_cfg = cfg.training.optimizer
    optimizer = AdamW(model.parameters(), lr=opt_cfg.lr, betas=tuple(opt_cfg.betas), eps=opt_cfg.eps, weight_decay=opt_cfg.weight_decay)

    total_steps = num_steps or 200000
    warmup = cfg.training.scheduler.warmup_steps
    # cosine schedule with warmup
    def lr_lambda(step):
        if step < warmup:
            return float(step) / max(1.0, warmup)
        progress = (step - warmup) / max(1, total_steps - warmup)
        return 0.5 * (1.0 + math.cos(math.pi * progress))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)

    scaler = GradScaler(enabled=(device == "cuda"))

    seq_len = cfg.training.seq_length
    batch_size = cfg.training.micro_batch_size
    grad_accum = cfg.training.gradient_accumulation
    effective_batch = batch_size * grad_accum

    # train_dataset = SimpleLMTextDataset(train_data_tensor, seq_len)
    # train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, drop_last=True, num_workers=2)
    train_loader = DataLoaderLite(batch_size, seq_len)
    if valid_data_tensor is not None:
        valid_dataset = SimpleLMTextDataset(valid_data_tensor, seq_len)
        valid_loader = DataLoader(valid_dataset, batch_size=batch_size, shuffle=False, drop_last=False, num_workers=2)
    else:
        valid_loader = None

    # Loss
    ce = nn.CrossEntropyLoss(ignore_index=-100)

    model.train()
    running_loss = 0.0
    step = 0
    epoch = 0
    start_time = time.time()
        # Optionally load pretrained weights
    if pretrained_checkpoint:
        try:
            ckpt = torch.load(pretrained_checkpoint, map_location=device, weights_only=False)
            model.load_state_dict(ckpt["model_state_dict"], strict=False)
            print(f"[Info] Loaded pretrained weights from {pretrained_checkpoint}")
            step = ckpt.get("step", 0)
        except Exception as e:
            print(f"[Warning] Could not load pretrained weights: {e}")
            # Optionally continue training from scratch
            if pretrained_checkpoint != "scratch":
                print("[Warning] Continuing training from scratch.")
    else:
        print("[Info] No pretrained weights provided. Continuing training from scratch.")
        # Optionally resume if checkpoint exists in output_dir/latest.pt
        latest_ckpt = os.path.join(output_dir, "latest.pt")
        if os.path.exists(latest_ckpt):
            ckpt = load_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler)
            step = ckpt.get("step", 0)
    print(f"Step: {step}")
    print(f"Total steps: {total_steps}")
    while step < total_steps:
        print(f"Step {step} started")
        epoch += 1
        for _ in range(len(train_loader.tokens) // (batch_size * seq_len) + 1):
            xb, yb = train_loader.next_batch() # [B, T]
            xb = xb.to(device)
            yb = yb.to(device)

            with autocast(enabled=(device == "cuda")):
                logits = model(xb)  # [B, S, V]
                loss = ce(logits.view(-1, logits.size(-1)), yb.view(-1))

            scaler.scale(loss / grad_accum).backward()

            if (step + 1) % grad_accum == 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.gradient_clipping)
                scaler.step(optimizer)
                scaler.update()
                optimizer.zero_grad()
                scheduler.step()

            running_loss += loss.item()
            step += 1

            if step % 100 == 0:
                avg_loss = running_loss / 100
                elapsed = time.time() - start_time
                print(f"[Step {step}] loss={avg_loss:.4f} lr={scheduler.get_last_lr()[0]:.3e} time={elapsed:.1f}s")
                running_loss = 0.0
                start_time = time.time()

            if step % 1000 == 0:
                # Generate sample text
                try:
                    model.eval()
                    with torch.no_grad():
                        # Use a proper text prompt instead of random tokens
                        seed_text = "The meaning of life is"
                        seed_tokens = enc.encode(seed_text)
                        # Ensure token IDs are valid
                        seed_tokens = [min(max(t, 0), cfg.model.vocab_size - 1) for t in seed_tokens]
                        seed = torch.tensor([seed_tokens]).to(device)
                        
                        out = generate(
                            model,
                            tokenizer_fn=lambda ids: enc.decode(ids[0].tolist()),
                            seed_ids=seed,
                            max_new_tokens=80,
                            temperature=1.0,  # Reduced from 1.2 for more stable generation
                            top_k=50,  # Enable top-k for more stable sampling
                            top_p=0.9,
                            repetition_penalty=1.1,  # Reduced from 1.2
                            device=device
                        )
                    txt = enc.decode(out[0].tolist())
                    print("\n=== SAMPLE @ STEP", step, "===\n")
                    print(txt)
                    print("\n" + "="*80 + "\n")
                except Exception as e:
                    print(f"[Warning] Generation failed at step {step}: {e}")
                    import traceback
                    traceback.print_exc()
                finally:
                    model.train()  # Switch back to training mode

            # Save checkpoints periodically
            if step % 1000 == 0:
                ckpt_path = os.path.join(output_dir, f"ckpt_step_{step}.pt")
                save_checkpoint(ckpt_path, model, optimizer, scheduler, scaler, step, cfg)
                # also update latest
                save_checkpoint(latest_ckpt, model, optimizer, scheduler, scaler, step, cfg)

            if step >= total_steps:
                break
        if step >= total_steps:
            break

    # final save
    final_path = os.path.join(output_dir, f"final_step_{step}.pt")
    save_checkpoint(final_path, model, optimizer, scheduler, scaler, step, cfg)
    print("[Training] finished.")
    return model


# ---------------------------
# Example quick-run helper (not top-level run)
# ---------------------------
def quick_demo_run():
    """
    Demo: builds model, creates random data, runs a few training steps and a generation.
    Useful to smoke-test the code.
    """
    cfg_path = "smollm_135m.yaml"
    cfg = SmolLMConfigLoader.load(cfg_path)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = SmolLM(cfg).to(device)
    tokenizer_vocab = cfg.model.vocab_size

    # Random toy data (replace with tokenizer outputs)
    data_len = 1024 * 128
    corpus = torch.randint(0, tokenizer_vocab, (data_len,), dtype=torch.long)
    # run a tiny training
    model.train()
    optimizer = AdamW(model.parameters(), lr=1e-4)
    xb = corpus[: cfg.training.seq_length].unsqueeze(0).to(device)
    yb = corpus[1: cfg.training.seq_length + 1].unsqueeze(0).to(device)

    logits = model(xb)
    loss_fn = nn.CrossEntropyLoss()
    loss = loss_fn(logits.view(-1, logits.size(-1)), yb.view(-1))
    loss.backward()
    optimizer.step()
    optimizer.zero_grad()
    print("Quick train step done; loss:", loss.item())

    # Generation demo
    seed = torch.randint(0, tokenizer_vocab, (1, 8), dtype=torch.long)
    out = generate(model, lambda ids: "<tok-ids>", seed, max_new_tokens=20, top_k=40, temperature=0.8, device=device)
    print("Generated shape:", out.shape)


# If executed as a script (optional)
if __name__ == "__main__":
    # quick_demo_run()  # uncomment to run a small smoke test
    print("Module loaded. Call train_loop(...) with your dataset tensors to start training.")
    cfg_path = "smollm_135m.yaml"
    train_loop(cfg_path, train_data_tensor=None, valid_data_tensor=None, output_dir="./checkpoints", num_steps=200000)