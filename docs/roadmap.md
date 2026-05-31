# Roadmap — MiniCode LLM

## Reality Check

| Constraint | What it means |
|---|---|
| RTX 4060 8GB (Ada Lovelace) | You can train **~50-150M param** models. Think GPT-2 Small, not GPT-4. Faster thanks to Ada tensor cores + native bf16. |
| Solo developer | Focus on **learning the architecture**, not competing with frontier models. |
| Code-focused | You'll use **The Stack v2 (permissive subset)** — real, licensed source code. |

**End product:** a **~124M parameter decoder-only transformer** that can do basic code completion in Python/JS/C++. Small but real.

## Timeline

| Phase | Duration | Cumulative | Git Tag |
|---|---|---|---|
| Phase 0: Setup | 1 day | 1 day | `v0.0-setup` |
| Phase 1: PyTorch refresh | 3-5 days | ~1 week | `v0.1-pytorch-refresh` |
| Phase 2: Tokenizer | 3-4 days | ~2 weeks | `v0.2-tokenizer` |
| Phase 3: Transformer | 2-3 weeks | ~5 weeks | `v0.3-transformer` |
| Phase 4: Data pipeline | 1 week | ~6 weeks | `v0.4-data-pipeline` |
| Phase 5: Training | 2-3 weeks | ~8-9 weeks | `v0.5-training` |
| Phase 6: Eval & generation | 1 week | **~10 weeks** | `v0.6-inference` |

**~2.5 months** at consistent evening/weekend pace alongside your internship.

## Model Spec

| Hyperparameter | Value |
|---|---|
| Architecture | Decoder-only transformer (GPT-style) |
| Layers | 12 |
| Attention heads | 12 |
| Embedding dimension | 768 |
| FFN dimension | 3072 (4× embed) |
| Context length | 1024 tokens |
| Vocab size | 32,000 (BPE) |
| **Total params** | **~124M** |

## Training Spec

| Setting | Value |
|---|---|
| Precision | bf16 (native on Ada Lovelace) |
| Optimizer | AdamW (β1=0.9, β2=0.95) |
| Learning rate | 6e-4 → cosine decay → 6e-5 |
| Batch size | 8-12 micro × 8-16 accumulation |
| Gradient clipping | max norm 1.0 |
| Total tokens | ~5-10B |
| Dataset | The Stack v2 (permissive subset) |
| Languages | Python, JavaScript, TypeScript, C, C++, Rust, Go |

## Detailed Phase Guides

See [docs/phases/](./phases/) for step-by-step guides for each phase.
