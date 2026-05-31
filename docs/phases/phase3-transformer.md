# Phase 3: Build the Transformer ⭐

**Duration:** 2-3 weeks 
**Branch:** `phase/3-transformer` 
**Tag:** `v0.3-transformer` 
**This is the core phase — where the real learning happens.**

## Objectives

- Implement every component of a GPT-style decoder-only transformer from scratch
- Understand attention, residual connections, and layer normalization deeply
- Assemble components into a complete language model
- Write comprehensive unit tests

## Model Configuration

Target: **GPT-2 Small scale (~124M parameters)**

| Hyperparameter | Value |
|---|---|
| Layers (n_layer) | 12 |
| Attention heads (n_head) | 12 |
| Embedding dimension (n_embd) | 768 |
| Feed-forward dimension | 3072 (4× n_embd) |
| Context length (block_size) | 1024 tokens |
| Vocab size | 32,000 |
| Dropout | 0.1 |
| **Total parameters** | **~124M** |

### Config as a Dataclass: `src/minicode/config.py`

```python
from dataclasses import dataclass

@dataclass
class MiniCodeConfig:
    vocab_size: int = 32_000
    n_layer: int = 12
    n_head: int = 12
    n_embd: int = 768
    block_size: int = 1024
    dropout: float = 0.1
    bias: bool = False  # modern practice: no bias in linear layers
```

## Week 1: Individual Components

Build each in `src/minicode/model.py`. Type hint everything.

### 1. Token + Positional Embeddings
```python
self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
```
- Token embedding: maps token ID → vector
- Positional embedding: maps position → vector (learned, not sinusoidal)
- Output: token_emb + pos_emb (element-wise add)

### 2. Single-Head Self-Attention
```python
class SelfAttention(nn.Module):
    def __init__(self, config):
        # Q, K, V projection matrices
        # Output projection
    def forward(self, x):
        # 1. Project x into Q, K, V
        # 2. Compute attention scores: Q @ K^T / sqrt(d_k)
        # 3. Apply causal mask (upper triangle = -inf)
        # 4. Softmax over last dim
        # 5. Weighted sum: scores @ V
        # 6. Output projection
```

**Do NOT use `nn.MultiheadAttention`.** Write it yourself.

### 3. Multi-Head Self-Attention
- Split embedding dim across heads: head_dim = n_embd / n_head = 64
- Each head attends to different aspects of the input
- Concatenate heads → output projection

### 4. Causal Mask
```python
# Register as buffer (not a parameter)
mask = torch.triu(torch.ones(block_size, block_size), diagonal=1).bool()
self.register_buffer("mask", mask)
```
- Prevents the model from looking at future tokens
- Without this, the model cheats during training

### 5. Feed-Forward Network (MLP)
```python
class FeedForward(nn.Module):
    def __init__(self, config):
        self.fc1 = nn.Linear(config.n_embd, 4 * config.n_embd, bias=config.bias)
        self.gelu = nn.GELU()
        self.fc2 = nn.Linear(4 * config.n_embd, config.n_embd, bias=config.bias)
        self.dropout = nn.Dropout(config.dropout)
```
- Expand → activate → contract
- GELU activation (not ReLU — modern practice)

### 6. Layer Normalization
- Use **Pre-LN** (normalize before attention/FFN), not Post-LN
- Pre-LN is more stable during training (modern standard)
```python
# Pre-LN pattern:
x = x + attention(layer_norm(x))
x = x + ffn(layer_norm(x))
```

## Week 2: Assembly

### 7. Transformer Block
```python
class TransformerBlock(nn.Module):
    def __init__(self, config):
        self.ln1 = nn.LayerNorm(config.n_embd)
        self.attn = MultiHeadAttention(config)
        self.ln2 = nn.LayerNorm(config.n_embd)
        self.ffn = FeedForward(config)

    def forward(self, x):
        x = x + self.attn(self.ln1(x))   # residual + attention
        x = x + self.ffn(self.ln2(x))    # residual + FFN
        return x
```

### 8. Full GPT Model
```python
class MiniCodeLM(nn.Module):
    def __init__(self, config):
        self.token_emb = nn.Embedding(config.vocab_size, config.n_embd)
        self.pos_emb = nn.Embedding(config.block_size, config.n_embd)
        self.drop = nn.Dropout(config.dropout)
        self.blocks = nn.ModuleList([TransformerBlock(config) for _ in range(config.n_layer)])
        self.ln_f = nn.LayerNorm(config.n_embd)  # final layer norm
        self.lm_head = nn.Linear(config.n_embd, config.vocab_size, bias=False)

        # Weight tying: share weights between token embedding and lm_head
        self.token_emb.weight = self.lm_head.weight
```

### 9. Weight Initialization
- Initialize linear layers with `N(0, 0.02)`
- Scale residual projections by `1/sqrt(2*n_layer)`
- This prevents the residual stream from exploding in deep networks

```python
def _init_weights(self, module):
    if isinstance(module, nn.Linear):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        if module.bias is not None:
            torch.nn.init.zeros_(module.bias)
    elif isinstance(module, nn.Embedding):
        torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
```

## Week 3: Sanity Checks & Tests

### Tests to write (`tests/test_model.py`):

1. **Shape tests**: verify output shapes for each component
   ```python
   def test_attention_output_shape():
       # Input: (batch, seq_len, n_embd) → Output: same shape
   ```

2. **Causal mask test**: verify position i can only attend to positions ≤ i

3. **Overfit single batch**: the model should memorize one small batch perfectly
   ```python
   def test_overfit_single_batch():
       # Train for 100 steps on one batch
       # Loss should drop below 0.1
   ```

4. **Parameter count**: verify total params ≈ 124M
   ```python
   def test_parameter_count():
       model = MiniCodeLM(MiniCodeConfig())
       n_params = sum(p.numel() for p in model.parameters())
       assert 120_000_000 < n_params < 130_000_000
   ```

5. **Gradient flow**: verify gradients are non-zero after backward pass

## Key Concepts to Understand

| Concept | One-line explanation |
|---|---|
| Self-attention | Each token decides how much to "look at" every other token |
| Causal mask | Prevents looking at future tokens (left-to-right generation) |
| Residual connections | Skip connections that help gradients flow through deep networks |
| Layer norm | Normalizes activations to stabilize training |
| Weight tying | Embedding and output layer share the same weight matrix (saves params) |
| Pre-LN vs Post-LN | Pre-LN (norm before sublayer) is more training-stable |

## Resources

| Resource | What it covers |
|---|---|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Original paper — skim sections 3.1-3.3 |
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Visual intuition, no math |
| [nanoGPT](https://github.com/karpathy/nanoGPT) | Clean reference — **don't copy, use as reference when stuck** |

## Completion Checklist

- [ ] All components implemented with type hints
- [ ] Multi-head attention works (not using nn.MultiheadAttention)
- [ ] Causal masking applied correctly
- [ ] Full model assembled and forward pass works
- [ ] Weight initialization implemented
- [ ] Weight tying between embedding and lm_head
- [ ] All unit tests passing
- [ ] `ruff check` and `ruff format` clean
- [ ] JOURNAL.md updated

## Git Checkpoint

```bash
git checkout -b phase/3-transformer
# ... work over 2-3 weeks, commit frequently ...
git commit -m "feat: implement multi-head self-attention"
git commit -m "feat: assemble full GPT model"
git commit -m "test: add transformer component unit tests"
# When done:
git checkout main
git merge phase/3-transformer
git tag -a v0.3-transformer -m "Phase 3: Transformer architecture complete"
```
