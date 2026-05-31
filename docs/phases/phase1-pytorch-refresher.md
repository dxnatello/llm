# Phase 1: PyTorch Refresher

**Duration:** 3-5 days 
**Branch:** `phase/1-pytorch-refresher` 
**Tag:** `v0.1-pytorch-refresh`

## Objectives

- Refresh PyTorch fundamentals: tensors, autograd, nn.Module
- Build intuition for the building blocks of transformers
- Learn the math *through code*, not textbooks

## What to Build

Do these in `notebooks/` — this is an exploration phase.

### 1. Manual Linear Layer
- Implement matrix multiplication + bias from scratch
- Compare output with `torch.nn.Linear`
- Understand: what does a linear layer actually compute?

### 2. Softmax from Scratch
```python
def softmax(x):
    # Subtract max for numerical stability
    x_shifted = x - x.max(dim=-1, keepdim=True).values
    exp_x = torch.exp(x_shifted)
    return exp_x / exp_x.sum(dim=-1, keepdim=True)
```
- Why do we subtract the max? (numerical stability)
- Visualize: what does softmax do to a vector of logits?

### 3. Simple Bigram Language Model
- Load a small text file (any Python source file)
- Build a character-level bigram model
- Train it: given character N, predict character N+1
- Generate text from it (it will be gibberish — that's fine)
- Key learning: this is the simplest possible language model

### 4. Cross-Entropy Loss
- Understand: why cross-entropy and not MSE for classification?
- Implement it manually, compare with `torch.nn.CrossEntropyLoss`
- See how loss decreases as the model learns

## Key Concepts to Understand

| Concept | Why it matters for LLMs |
|---|---|
| `torch.Tensor` | All data flows as tensors |
| `autograd` / `.backward()` | How the model learns (gradient computation) |
| `nn.Module` | Base class for all model components you'll build |
| `nn.Parameter` | Learnable weights |
| Batching | Processing multiple samples simultaneously for speed |
| `.to(device)` | Moving data/model to GPU |
| `torch.no_grad()` | Disabling gradients during inference |

## Resources

| Resource | What it covers |
|---|---|
| [Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | Full GPT from scratch — **watch this first** |
| [PyTorch 60-min Blitz](https://pytorch.org/tutorials/beginner/deep_learning_60min_blitz.html) | Official quickstart if you need a refresher |

> **Note:** You don't need to master every PyTorch feature. Focus on the concepts in the table above — they're what you'll use in every phase.

## Completion Checklist

- [ ] Manual linear layer implemented and tested
- [ ] Softmax implemented with numerical stability
- [ ] Bigram model trained and generating (bad) text
- [ ] Cross-entropy loss understood and implemented
- [ ] Notebooks committed to `notebooks/`
- [ ] JOURNAL.md updated with learnings

## Git Checkpoint

```bash
git checkout -b phase/1-pytorch-refresher
# ... work ...
git add .
git commit -m "feat: complete pytorch refresher exercises"
git checkout main
git merge phase/1-pytorch-refresher
git tag -a v0.1-pytorch-refresh -m "Phase 1: PyTorch refresher complete"
```
