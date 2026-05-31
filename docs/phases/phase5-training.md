# Phase 5: Training

**Duration:** 2-3 weeks 
**Branch:** `phase/5-training` 
**Tag:** `v0.5-training`

## Objectives

- Implement a complete training loop from scratch (no Trainer/Lightning)
- Use mixed precision, gradient accumulation, and gradient clipping
- Set up wandb experiment tracking
- Train the model on ~5-10B tokens of code
- Implement checkpointing and resume-from-checkpoint

## Training Configuration

### Hardware: RTX 4060 Laptop (8GB VRAM, Ada Lovelace)

| Setting | Value | Why |
|---|---|---|
| Micro batch size | 8-12 | Fits in 8GB VRAM with bf16 |
| Gradient accumulation steps | 8-16 | Simulates larger effective batch |
| Effective batch size | ~96-192 sequences | Solid for 124M param model |
| Precision | **bf16** | Ada Lovelace has native bf16 tensor cores |
| `torch.compile` | Yes | Free 10-30% speedup on Ada architecture |
| Optimizer | AdamW | Standard for transformers |
| Learning rate | 6e-4, cosine decay → 6e-5 | GPT-2 recipe |
| Warmup steps | 2000 | Stabilizes early training |
| Max grad norm | 1.0 | Gradient clipping for stability |
| Weight decay | 0.1 | Regularization (applied to non-bias, non-LN params) |
| Total tokens | ~5-10B | Feasible in ~1-2 weeks on 4060 |

## Implementation: `src/minicode/train.py`

### 1. Training Loop Structure

```python
def train(config, model, train_loader, val_loader):
    optimizer = configure_optimizer(model, config)
    scheduler = get_cosine_schedule_with_warmup(optimizer, config)
    scaler = torch.amp.GradScaler()  # for mixed precision

    model = torch.compile(model)  # free speedup on RTX 4060

    for step in range(config.max_steps):
        model.train()
        optimizer.zero_grad()

        # Gradient accumulation
        for micro_step in range(config.grad_accum_steps):
            x, y = next(train_iter)
            x, y = x.to(device), y.to(device)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(x)
                loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1))
                loss = loss / config.grad_accum_steps  # scale loss

            loss.backward()

        # Gradient clipping
        torch.nn.utils.clip_grad_norm_(model.parameters(), config.max_grad_norm)

        optimizer.step()
        scheduler.step()

        # Logging, eval, checkpointing...
```

> **Important:** Write this loop yourself. Don't use PyTorch Lightning or HuggingFace Trainer. The training loop is where deep understanding comes from.

### 2. Mixed Precision (bf16)

```python
# Ada Lovelace (RTX 4060) has native bf16 tensor cores
# Use bf16, NOT fp16 — bf16 has better numerical range
with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
    logits = model(x)
    loss = F.cross_entropy(...)
```

### 3. Optimizer Configuration

Not all parameters should get weight decay:
```python
def configure_optimizer(model, config):
    # Separate params into decay and no-decay groups
    decay_params = []     # Linear weights, embeddings
    no_decay_params = []  # Biases, LayerNorm weights

    for name, param in model.named_parameters():
        if param.dim() >= 2:
            decay_params.append(param)
        else:
            no_decay_params.append(param)

    return torch.optim.AdamW([
        {"params": decay_params, "weight_decay": config.weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ], lr=config.learning_rate, betas=(0.9, 0.95))
```

### 4. Learning Rate Schedule

Cosine decay with linear warmup:
```
LR
│  /‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾‾\
│ /                          \
│/                            \___
└────────────────────────────────── steps
  warmup     cosine decay      min_lr
```

### 5. Checkpointing

Save everything needed to resume training:
```python
def save_checkpoint(model, optimizer, scheduler, step, loss, path):
    torch.save({
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "step": step,
        "loss": loss,
        "config": config,
    }, path)
```

- Save every N steps (e.g., every 1000 steps)
- Keep the best model based on validation loss
- Keep last 3 checkpoints (delete older ones to save disk)
- **Checkpoints go in `checkpoints/` — gitignored!**

### 6. Wandb Logging

```python
import wandb

wandb.init(project="minicode", config=vars(config))

# Log every step:
wandb.log({
    "train/loss": loss.item(),
    "train/lr": scheduler.get_last_lr()[0],
    "train/grad_norm": grad_norm,
    "train/tokens_per_sec": tokens_per_sec,
    "train/step": step,
})

# Log eval metrics periodically:
wandb.log({
    "val/loss": val_loss,
    "val/perplexity": math.exp(val_loss),
})
```

### 7. Validation

Run eval every N steps:
```python
@torch.no_grad()
def evaluate(model, val_loader, config):
    model.eval()
    losses = []
    for _ in range(config.eval_steps):
        x, y = next(val_iter)
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(x.to(device))
            loss = F.cross_entropy(logits.view(-1, logits.size(-1)), y.view(-1).to(device))
        losses.append(loss.item())
    return sum(losses) / len(losses)
```

### 8. Script: `scripts/train_model.py`

```python
from minicode.config import MiniCodeConfig, TrainingConfig
from minicode.model import MiniCodeLM
from minicode.data import CodeDataset
from minicode.train import train

def main():
    config = TrainingConfig()
    model = MiniCodeLM(MiniCodeConfig()).to("cuda")

    print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

    train_loader = CodeDataset(tokenizer, split="train")
    val_loader = CodeDataset(tokenizer, split="validation")

    train(config, model, train_loader, val_loader)
```

## What to Watch During Training

| Metric | Healthy sign | Problem sign |
|---|---|---|
| Loss | Smooth downward curve | Spikes, NaN, plateaus early |
| Learning rate | Warmup → peak → smooth decay | N/A |
| Gradient norm | Stable ~0.5-2.0 | Exploding (>10) or vanishing (~0) |
| Tokens/sec | Consistent throughput | Drops (data pipeline bottleneck) |
| Val loss | Tracks train loss, slightly higher | Diverges from train (overfitting) |
| GPU utilization | >90% | <50% (data loading is the bottleneck) |

## Common Training Issues

| Issue | Likely cause | Fix |
|---|---|---|
| Loss goes NaN | Learning rate too high, or fp16 overflow | Lower LR, use bf16 instead of fp16 |
| Loss plateaus early | LR too low, or data quality issues | Raise LR, check data pipeline |
| OOM (out of memory) | Batch too large | Reduce micro batch, increase grad accum |
| Training is slow | No torch.compile, data loading bottleneck | Enable compile, use more workers, prefetch |
| Loss spikes | Bad data batch, or LR too high | Add gradient clipping, check data |

## Completion Checklist

- [ ] Training loop with gradient accumulation
- [ ] Mixed precision (bf16) working
- [ ] Learning rate schedule (cosine + warmup)
- [ ] Gradient clipping
- [ ] Checkpointing + resume support
- [ ] wandb logging (loss, LR, grad norm, throughput)
- [ ] Validation eval running periodically
- [ ] `torch.compile` enabled
- [ ] Best model saved based on val loss
- [ ] Training launched and running on real data
- [ ] JOURNAL.md updated with training observations

## Git Checkpoint

```bash
git checkout -b phase/5-training
# ... work ...
git commit -m "feat: training loop with mixed precision and grad accumulation"
git commit -m "feat: wandb logging and checkpointing"
# Don't commit checkpoints! They're gitignored.
git checkout main
git merge phase/5-training
git tag -a v0.5-training -m "Phase 5: Training loop complete"
```
