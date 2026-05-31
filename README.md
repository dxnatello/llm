# MiniCode 🧠

A ~124M parameter code-focused language model, built from scratch in PyTorch.

## What Is This?

A learning project to build a GPT-style transformer that understands code. Every component — from tokenizer to training loop — is implemented by hand. The goal is deep understanding, not competing with frontier models.

### Specs

| | |
|---|---|
| **Architecture** | Decoder-only transformer (GPT-2 Small) |
| **Parameters** | ~124M |
| **Context** | 1024 tokens |
| **Vocab** | 32,000 (BPE, trained on code) |
| **Dataset** | The Stack v2 — permissive subset |
| **Languages** | Python, JS, TS, C, C++, Rust, Go |
| **Hardware** | RTX 4060 Laptop (8GB VRAM) |

## Documentation

All documentation lives in [`docs/`](./docs/README.md):

- [Roadmap](./docs/roadmap.md) — timeline and model specs
- [Phase Guides](./docs/phases/) — step-by-step build guides
- [Git Workflow](./docs/git-workflow.md) — branching and commit conventions
- [Developer Practices](./docs/developer-practices.md) — code quality, testing, reproducibility
- [Resources](./docs/resources.md) — curated learning materials

## Quick Start

```bash
# Clone and setup
git clone <your-repo-url>
cd llm
uv sync

# Activate environment
# On Windows:
.venv\Scripts\activate
# On macOS/Linux:
source .venv/bin/activate

# Run linting
uv run ruff check .

# Run tests
uv run pytest tests/ -v
```

## Project Structure

```
llm/
├── src/minicode/       # Core package
│   ├── model.py        # Transformer architecture
│   ├── tokenizer.py    # Tokenizer utilities
│   ├── data.py         # Data pipeline
│   ├── train.py        # Training loop
│   ├── generate.py     # Inference
│   └── config.py       # Hyperparameters
├── scripts/            # Runnable scripts
├── tests/              # Unit tests
├── notebooks/          # Exploration
├── docs/               # Documentation
├── checkpoints/        # Model saves (gitignored)
├── data/               # Data cache (gitignored)
└── JOURNAL.md          # Learning journal
```

## License

MIT
