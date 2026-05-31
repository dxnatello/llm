# Phase 0: Project Setup

**Duration:** ~1 day 
**Branch:** `phase/0-setup` 
**Tag:** `v0.0-setup`

## Objectives

- Initialize the project with `uv` and proper Python packaging
- Set up Git with branching strategy and `.gitignore`
- Configure code quality tooling (Ruff, pre-commit, pytest)
- Create the project directory structure
- Set up environment variables for API keys

## Project Structure

```
minicode/
├── pyproject.toml              # project metadata, deps, tool configs
├── .gitignore                  # checkpoints, data, caches, .env
├── .env.example                # template for secrets (wandb key, HF token)
├── .pre-commit-config.yaml     # auto-lint on every commit
├── ruff.toml                   # linter + formatter config
├── src/
│   └── minicode/               # your package
│       ├── __init__.py
│       ├── model.py            # transformer architecture
│       ├── tokenizer.py        # tokenizer training & loading
│       ├── data.py             # dataset & dataloader
│       ├── train.py            # training loop
│       ├── generate.py         # inference / text generation
│       └── config.py           # hyperparameters (dataclass-based)
├── scripts/
│   ├── train_tokenizer.py
│   ├── prepare_data.py
│   └── train_model.py
├── tests/
│   ├── test_model.py
│   ├── test_tokenizer.py
│   └── test_data.py
├── checkpoints/                # model saves (gitignored)
├── data/                       # local data cache (gitignored)
├── notebooks/                  # for exploration only
├── logs/                       # training logs (gitignored)
├── docs/                       # project documentation
├── JOURNAL.md                  # learning journal
└── README.md
```

## Steps

### 1. Python Project with uv

```bash
# Already done by user:
uv init
uv venv
```

Update `pyproject.toml` with proper metadata, dependencies, and tool configs.

**Core dependencies:**
- `torch` (with CUDA) — the deep learning framework
- `tokenizers` (HuggingFace) — fast BPE tokenizer training in Rust
- `datasets` (HuggingFace) — streaming datasets without downloading TBs
- `wandb` — experiment tracking and visualization
- `rich` — pretty console logging
- `python-dotenv` — load `.env` files

**Dev dependencies:**
- `ruff` — linting + formatting (replaces black, flake8, isort — all in one)
- `pre-commit` — auto-runs ruff on every commit
- `pytest` — unit tests for model components

### 2. Git Setup

```bash
git init
git add .
git commit -m "feat: initial project scaffold"
```

### 3. Configure Ruff

Create `ruff.toml`:
```toml
line-length = 100
target-version = "py312"

[lint]
select = ["E", "F", "I", "N", "W", "UP"]

[format]
quote-style = "double"
indent-style = "space"
```

### 4. Configure Pre-commit

Create `.pre-commit-config.yaml`:
```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.11.12
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

Install hooks:
```bash
uv run pre-commit install
```

### 5. Environment Variables

Create `.env.example`:
```
WANDB_API_KEY=your_key_here
HF_TOKEN=your_huggingface_token_here
```

Copy to `.env` and fill in your actual keys.

### 6. Create JOURNAL.md

Start your learning journal:
```markdown
# MiniCode — Learning Journal

## Goals
- Build a ~124M parameter code-focused LLM from scratch
- Learn transformer architecture deeply through implementation
- Follow professional development practices

## Session Log

### [Date] — Session 1: Project Setup
- Set up uv project, Git, Ruff, pre-commit
- Created project structure
- ...
```

## Completion Checklist

- [ ] `uv` initialized with all dependencies
- [ ] Git initialized with `.gitignore`
- [ ] Ruff + pre-commit configured and working
- [ ] `.env.example` created, `.env` filled with real keys
- [ ] `wandb` account created
- [ ] HuggingFace account created (for dataset access)
- [ ] `JOURNAL.md` started
- [ ] All files committed and tagged `v0.0-setup`

## Git Checkpoint

```bash
git add .
git commit -m "feat: initial project scaffold with tooling"
git tag -a v0.0-setup -m "Phase 0: Project setup complete"
```
