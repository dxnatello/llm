# Developer Practices

## Code Quality

### Ruff (Linting + Formatting)

Ruff replaces black, flake8, isort, and more — all in one fast tool.

**`ruff.toml`:**
```toml
line-length = 100
target-version = "py312"

[lint]
select = [
    "E",   # pycodestyle errors
    "F",   # pyflakes
    "I",   # isort (import sorting)
    "N",   # pep8-naming
    "W",   # pycodestyle warnings
    "UP",  # pyupgrade (modern Python syntax)
]

[format]
quote-style = "double"
indent-style = "space"
```

**Usage:**
```bash
# Lint and auto-fix
uv run ruff check --fix .

# Format
uv run ruff format .
```

### Pre-commit Hooks

Auto-run Ruff on every commit so bad code never makes it in.

**`.pre-commit-config.yaml`:**
```yaml
repos:
  - repo: https://github.com/astral-sh/ruff-pre-commit
    rev: v0.11.12
    hooks:
      - id: ruff
        args: [--fix]
      - id: ruff-format
```

**Setup:**
```bash
uv add --dev pre-commit
uv run pre-commit install
# Test it:
uv run pre-commit run --all-files
```

### Type Hints

Use type hints on all function signatures. You don't need to be obsessive — but function inputs and outputs should always be typed.

```python
# Good
def create_causal_mask(seq_len: int, device: torch.device) -> torch.Tensor:
    ...

def train_step(
    model: nn.Module,
    batch: tuple[torch.Tensor, torch.Tensor],
    optimizer: torch.optim.Optimizer,
) -> float:
    ...

# Bad
def create_causal_mask(seq_len, device):
    ...
```

### Docstrings

Use Google-style docstrings for public functions and classes:

```python
class MultiHeadAttention(nn.Module):
    """Multi-head self-attention with causal masking.

    Splits the embedding dimension across multiple heads, each attending
    independently, then concatenates and projects the results.

    Args:
        config: Model configuration containing n_embd, n_head, dropout, etc.
    """

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply multi-head causal self-attention.

        Args:
            x: Input tensor of shape (batch, seq_len, n_embd).

        Returns:
            Output tensor of same shape as input.
        """
```

## Testing

### pytest Setup

```bash
uv add --dev pytest
```

**Run tests:**
```bash
uv run pytest tests/ -v
```

### What to Test

| Component | Test |
|---|---|
| Attention | Output shape matches input shape |
| Causal mask | Position i can only attend to positions ≤ i |
| Feed-forward | Output shape, GELU activation applied |
| Full model | Forward pass, parameter count, gradient flow |
| Tokenizer | Encode/decode roundtrip: `decode(encode(text)) == text` |
| Data pipeline | Batch shapes, packing correctness |
| Overfit test | Model can memorize a single batch (loss → ~0) |

### Test Naming Convention

```python
# tests/test_model.py

def test_attention_output_shape():
    """Multi-head attention should preserve input shape."""

def test_causal_mask_prevents_future_attention():
    """Position i should not attend to any position j > i."""

def test_model_parameter_count():
    """GPT-2 Small config should have ~124M parameters."""

def test_overfit_single_batch():
    """Model should memorize one batch in <100 steps."""
```

## Reproducibility

### Random Seeds

Set seeds at the start of every script:

```python
import random
import numpy as np
import torch

def set_seed(seed: int = 42) -> None:
    """Set all random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    # For fully deterministic behavior (slower):
    # torch.backends.cudnn.deterministic = True
    # torch.backends.cudnn.benchmark = False
```

### Config-Driven Experiments

All hyperparameters live in dataclasses — never hardcoded in the training loop:

```python
@dataclass
class TrainingConfig:
    # Optimization
    learning_rate: float = 6e-4
    min_lr: float = 6e-5
    weight_decay: float = 0.1
    max_grad_norm: float = 1.0
    betas: tuple[float, float] = (0.9, 0.95)

    # Schedule
    warmup_steps: int = 2000
    max_steps: int = 100_000

    # Batching
    micro_batch_size: int = 8
    grad_accum_steps: int = 16

    # Eval & logging
    eval_interval: int = 500
    eval_steps: int = 50
    log_interval: int = 10
    save_interval: int = 1000

    # System
    device: str = "cuda"
    dtype: str = "bfloat16"
    compile: bool = True
    seed: int = 42
```

Every training run logs the full config to wandb so you can always reproduce it.

## Environment Variables

### `.env.example` (committed to Git):
```
WANDB_API_KEY=your_key_here
HF_TOKEN=your_huggingface_token_here
```

### `.env` (gitignored, contains real keys):
```
WANDB_API_KEY=abc123...
HF_TOKEN=hf_xyz...
```

### Loading in code:
```python
from dotenv import load_dotenv
load_dotenv()  # loads .env into os.environ
```

## Project Hygiene Checklist

Run these before merging any phase to `main`:

- [ ] `uv run ruff check .` — no lint errors
- [ ] `uv run ruff format --check .` — formatting is consistent
- [ ] `uv run pytest tests/ -v` — all tests pass
- [ ] No hardcoded hyperparameters in training code
- [ ] All functions have type hints
- [ ] Public functions have docstrings
- [ ] JOURNAL.md updated
- [ ] Commit messages follow conventional format
