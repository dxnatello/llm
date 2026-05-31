# Git Workflow

## Branching Strategy

Keep it simple — you're solo, no need for GitFlow.

```
main ─────●─────●─────●─────●─────●─────●─────●──▶
          │     │     │     │     │     │     │
          v0.0  v0.1  v0.2  v0.3  v0.4  v0.5  v0.6
```

- **`main`** — stable, working code. Every merge here should build and pass tests.
- **`phase/X-name`** — one branch per phase. Work here, merge when done.

### Workflow for Each Phase

```bash
# 1. Create phase branch
git checkout -b phase/3-transformer

# 2. Work, commit often with conventional commits
git add .
git commit -m "feat: implement single-head self-attention"
git commit -m "feat: add causal mask to attention"
git commit -m "test: attention output shape tests"

# 3. When phase is complete, merge to main
git checkout main
git merge phase/3-transformer

# 4. Tag the completion
git tag -a v0.3-transformer -m "Phase 3: Transformer architecture complete"

# 5. Push (if using a remote)
git push origin main --tags
```

## Conventional Commits

Use [Conventional Commits](https://www.conventionalcommits.org/) format — it builds good habits and makes your Git log readable.

| Prefix | When to use | Example |
|---|---|---|
| `feat:` | New functionality | `feat: implement multi-head attention` |
| `fix:` | Bug fix | `fix: causal mask shape mismatch for batch dim` |
| `refactor:` | Code restructuring (no behavior change) | `refactor: extract attention into separate class` |
| `test:` | Adding or updating tests | `test: add overfit-single-batch test` |
| `docs:` | Documentation changes | `docs: add training instructions to README` |
| `chore:` | Maintenance, deps, tooling | `chore: update torch to 2.6` |
| `perf:` | Performance improvement | `perf: enable torch.compile for 20% speedup` |

### Good Commit Messages

```
feat: implement multi-head self-attention

- Split embedding dim across 12 heads (head_dim=64)
- Each head has independent Q, K, V projections
- Concatenate heads and apply output projection
- Causal mask prevents attending to future tokens
```

### Bad Commit Messages

```
update model.py          ← what changed?
fix stuff                ← what stuff?
WIP                      ← commit when it's done, not before
```

## Phase Tags

Tag every completed phase so you can always go back:

| Tag | Phase |
|---|---|
| `v0.0-setup` | Project setup complete |
| `v0.1-pytorch-refresh` | PyTorch refresher complete |
| `v0.2-tokenizer` | Tokenizer trained and working |
| `v0.3-transformer` | Full transformer architecture with tests |
| `v0.4-data-pipeline` | Streaming data pipeline working |
| `v0.5-training` | Training loop complete, model trained |
| `v0.6-inference` | Generation and evaluation complete |

### Useful Tag Commands

```bash
# List all tags
git tag -l

# Show tag details
git show v0.3-transformer

# Checkout a specific version
git checkout v0.3-transformer

# Go back to latest
git checkout main
```

## .gitignore

```gitignore
# Model checkpoints (can be 500MB+ each)
checkpoints/
*.pt
*.bin
*.safetensors

# Data
data/

# Logs & experiment tracking
logs/
wandb/

# Environment
.env
.venv/
__pycache__/
*.py[oc]

# Build artifacts
build/
dist/
wheels/
*.egg-info

# Notebooks
.ipynb_checkpoints/

# OS files
.DS_Store
Thumbs.db

# IDE
.vscode/
.idea/
```

> **Warning:** Never commit model checkpoints or datasets to Git. A single checkpoint can be 500MB+. Use HuggingFace Hub or cloud storage for large files.

## What to Commit vs. What to Gitignore

| Commit ✅ | Gitignore ❌ |
|---|---|
| All source code (`src/`, `scripts/`) | Model checkpoints (`checkpoints/`) |
| Tests (`tests/`) | Training data (`data/`) |
| Documentation (`docs/`) | Virtual environment (`.venv/`) |
| Config files (`pyproject.toml`, `ruff.toml`) | API keys (`.env`) |
| Trained tokenizer config (`tokenizer.json`) | Wandb logs (`wandb/`) |
| Notebooks (`notebooks/`) | Compiled Python (`__pycache__/`) |
| `JOURNAL.md` | OS files (`Thumbs.db`, `.DS_Store`) |
| `.env.example` (template, no secrets) | |

## Commit Frequency Guide

- **Commit often** — after each logical unit of work
- **Don't commit broken code** to `main`
- **It's fine to commit broken code** on phase branches (that's what branches are for)
- **Aim for 2-5 commits per working session**
- **Write meaningful messages** — your future self will thank you
