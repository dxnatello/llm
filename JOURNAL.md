# MiniCode — Learning Journal

## Goals

- Build a ~124M parameter code-focused LLM from scratch
- Learn transformer architecture deeply through implementation
- Follow professional development practices (Git, testing, linting)
- Train on real code data (The Stack v2)

## Session Log

<!-- 
After each session, add an entry below with:
- Date and session number
- What you built / learned
- What confused you
- What you'd do differently
- Time spent
-->

### 2026-05-31 — Session 1: Project Setup

- [x] Set up uv project and Git
- [x] Created documentation structure
- [x] Configured Ruff and pre-commit
- [x] Setup custom PyTorch CUDA index with uv

**Time spent:** 1 hour
**Mood:** 🟢
**Key takeaway:** Setting up uv with custom PyTorch CUDA indices makes reproducible environment configuration on Windows clean and straightforward.

---

### 2026-05-31 — Session 2: PyTorch Refresher — Linear, Softmax, Bigram & Cross-Entropy

- [x] Implement manual linear layer and verify with nn.Linear
- [x] Implement softmax from scratch with numerical stability check
- [x] Train a character-level bigram language model on README.md
- [x] Implement manual cross-entropy loss and verify with F.cross_entropy

**Time spent:** 1.5 hours
**Mood:** 🟢
**Key takeaway:** A character-level bigram model maps each individual character to a probability distribution over the next character using an embedding table. Cross-entropy loss is mathematically structured to optimize next-token prediction by measuring the divergence between the true one-hot distribution and the model's logits. Computing it using `logits - torch.logsumexp(logits, dim=1)` combines the subtraction for numerical stability and log-likelihood calculation in a clean, stable single step.

---
