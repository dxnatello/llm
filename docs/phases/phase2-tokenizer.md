# Phase 2: Tokenizer

**Duration:** 3-4 days 
**Branch:** `phase/2-tokenizer` 
**Tag:** `v0.2-tokenizer`

## Objectives

- Understand how text becomes numbers (tokenization)
- Implement a basic BPE tokenizer manually to learn the algorithm
- Train a production BPE tokenizer using HuggingFace `tokenizers` on code data
- Vocab size target: **32,000 tokens**

## Why Tokenization Matters

Your model doesn't see text — it sees integer sequences. The tokenizer defines:
- **Vocabulary**: what "words" (tokens) the model knows
- **Granularity**: character-level? word-level? subword?
- **Efficiency**: fewer tokens per document = faster training, longer effective context

For code, tokenization is especially tricky:
- Whitespace and indentation are syntactically meaningful
- Variable names can be anything (`myVar`, `x_1`, `calculateTotalPrice`)
- Mixed natural language (comments, strings) and syntax

## Day 1-2: Manual BPE Implementation

Implement Byte Pair Encoding from scratch on a small text (~500 lines of Python code).

### BPE Algorithm (simplified)
1. Start with character-level tokens (each byte is a token)
2. Count all adjacent token pairs in the corpus
3. Merge the most frequent pair into a new token
4. Repeat steps 2-3 until you reach desired vocab size

### What to implement in `notebooks/`:
```python
def train_bpe(text: str, num_merges: int) -> dict:
    """Train a BPE tokenizer on raw text."""
    # 1. Convert text to list of bytes
    # 2. For each merge step:
    #    a. Count all adjacent pairs
    #    b. Find the most frequent pair
    #    c. Merge all occurrences
    #    d. Record the merge rule
    # 3. Return merge rules + vocab

def encode(text: str, merges: dict) -> list[int]:
    """Convert text to token IDs using learned merges."""

def decode(token_ids: list[int], vocab: dict) -> str:
    """Convert token IDs back to text."""
```

### Key learnings:
- How merges build up from bytes → common subwords → whole words
- Why `def` and `return` become single tokens quickly (very frequent in code)
- Why rare variable names get split into subwords

## Day 3-4: Production Tokenizer with HuggingFace

Use the `tokenizers` library to train a real tokenizer on code data.

### Implementation: `src/minicode/tokenizer.py`

```python
from tokenizers import Tokenizer, models, trainers, pre_tokenizers
from pathlib import Path

def train_tokenizer(
    data_iterator,
    vocab_size: int = 32_000,
    save_path: Path = Path("tokenizer.json"),
) -> Tokenizer:
    """Train a BPE tokenizer on code data."""
    tokenizer = Tokenizer(models.BPE())
    tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)

    trainer = trainers.BpeTrainer(
        vocab_size=vocab_size,
        special_tokens=["<|endoftext|>", "<|pad|>"],
        show_progress=True,
    )

    tokenizer.train_from_iterator(data_iterator, trainer=trainer)
    tokenizer.save(str(save_path))
    return tokenizer
```

### Train on a subset of The Stack:
```python
from datasets import load_dataset

ds = load_dataset(
    "bigcode/the-stack-v2-train-smol-ids",
    split="train",
    streaming=True,
)

# Filter for Python, JS, C++ etc.
# Feed text content to the tokenizer trainer
```

### Script: `scripts/train_tokenizer.py`
- Load streaming dataset
- Filter languages
- Train tokenizer
- Save to `tokenizer.json` (this file IS committed to git — it's small)

## Special Tokens

| Token | Purpose |
|---|---|
| `<\|endoftext\|>` | Separates documents during training |
| `<\|pad\|>` | Padding for batching (we'll use packing instead, so rarely used) |

## Completion Checklist

- [ ] Manual BPE implemented and tested on small text
- [ ] Understood byte-level BPE and merge rules
- [ ] Production tokenizer trained on code data subset
- [ ] `tokenizer.json` saved and committed
- [ ] `src/minicode/tokenizer.py` with load/encode/decode utilities
- [ ] Verified: encode(decode(tokens)) == tokens (roundtrip)
- [ ] JOURNAL.md updated

## Git Checkpoint

```bash
git checkout -b phase/2-tokenizer
# ... work ...
git add .
git commit -m "feat: BPE tokenizer trained on code data (32k vocab)"
git checkout main
git merge phase/2-tokenizer
git tag -a v0.2-tokenizer -m "Phase 2: Tokenizer complete"
```
