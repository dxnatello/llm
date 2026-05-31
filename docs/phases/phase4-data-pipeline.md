# Phase 4: Data Pipeline

**Duration:** ~1 week 
**Branch:** `phase/4-data-pipeline` 
**Tag:** `v0.4-data-pipeline`

## Objectives

- Set up streaming data loading from The Stack v2
- Build an efficient data pipeline with document packing
- Implement data quality filters for code
- Create train/validation splits

## Dataset: The Stack v2 (Permissive Subset)

| Property | Detail |
|---|---|
| Source | GitHub repositories with permissive licenses (Apache, MIT, BSD) |
| Content | Real source code across many programming languages |
| Access | HuggingFace `datasets` with **streaming** (no bulk download) |
| License | Permissive subset only — ethically sourced |

### Target Languages

Filter for languages most relevant to CS/coding:
- Python, JavaScript, TypeScript
- C, C++, Rust, Go
- Java (optional — large but verbose)

## Implementation: `src/minicode/data.py`

### 1. Streaming Data Loading

```python
from datasets import load_dataset

def get_code_stream(languages: list[str], split: str = "train"):
    """Stream code data from The Stack v2."""
    ds = load_dataset(
        "bigcode/the-stack-v2-train-smol-ids",
        split=split,
        streaming=True,
        trust_remote_code=True,
    )
    # Filter by language
    # Yield document text
```

> **Note:** You need a HuggingFace token with access to The Stack. Set `HF_TOKEN` in your `.env`.

### 2. Document Packing

Instead of padding each document to `block_size` (wastes compute), **pack** multiple documents together:

```
[Doc1 tokens] <|endoftext|> [Doc2 tokens] <|endoftext|> [Doc3...]
↓ slice into chunks of block_size (1024)
[chunk1: 1024 tokens] [chunk2: 1024 tokens] [chunk3: 1024 tokens] ...
```

- No padding waste
- `<|endoftext|>` tells the model where one file ends and another begins
- Each training sample is exactly 1024 tokens

### 3. Data Quality Filters

Not all code is good training data. Filter out:

| Filter | Why |
|---|---|
| Files < 100 bytes | Too short to be meaningful |
| Files > 100KB | Likely auto-generated or data dumps |
| High % of non-ASCII | Binary files mistakenly included |
| Auto-generated markers | Files with "DO NOT EDIT", "auto-generated" |
| Very low alphabetic ratio | Likely minified JS or data files |

### 4. DataLoader

```python
class CodeDataset(torch.utils.data.IterableDataset):
    """Streaming dataset that packs code documents into fixed-length chunks."""

    def __init__(self, tokenizer, block_size: int = 1024, split: str = "train"):
        self.tokenizer = tokenizer
        self.block_size = block_size
        self.split = split

    def __iter__(self):
        buffer = []
        for document in self.get_filtered_stream():
            tokens = self.tokenizer.encode(document)
            buffer.extend(tokens + [self.eos_token_id])

            while len(buffer) >= self.block_size + 1:
                chunk = buffer[:self.block_size + 1]
                buffer = buffer[self.block_size + 1:]
                x = torch.tensor(chunk[:-1], dtype=torch.long)
                y = torch.tensor(chunk[1:], dtype=torch.long)
                yield x, y
```

### 5. Script: `scripts/prepare_data.py`

- Test the full pipeline: stream → filter → tokenize → pack → batch
- Log statistics: tokens/sec, language distribution, filter rejection rates
- Verify shapes: `x.shape == (block_size,)`, `y.shape == (block_size,)`

## Validation Split

- Hold out ~1-2% of data for validation
- Use a deterministic split (e.g., hash of filename)
- Eval loss on validation set is your primary metric during training

## Completion Checklist

- [ ] Streaming data loader working with The Stack v2
- [ ] Language filtering implemented
- [ ] Data quality filters applied
- [ ] Document packing with `<|endoftext|>` separators
- [ ] Train/val split implemented
- [ ] DataLoader yields `(x, y)` pairs of shape `(block_size,)`
- [ ] Pipeline tested end-to-end with real data
- [ ] `tests/test_data.py` passing
- [ ] JOURNAL.md updated

## Git Checkpoint

```bash
git checkout -b phase/4-data-pipeline
# ... work ...
git commit -m "feat: streaming data pipeline with packing and filters"
git checkout main
git merge phase/4-data-pipeline
git tag -a v0.4-data-pipeline -m "Phase 4: Data pipeline complete"
```
