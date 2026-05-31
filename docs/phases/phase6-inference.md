# Phase 6: Inference & Evaluation

**Duration:** ~1 week  
**Branch:** `phase/6-inference`  
**Tag:** `v0.6-inference`

## Objectives

- Implement text generation with multiple decoding strategies
- Build an interactive code completion demo
- Evaluate the model qualitatively and with benchmarks
- Upload the final model to HuggingFace Hub (optional)

## Decoding Strategies

Implement each in `src/minicode/generate.py`:

### 1. Greedy Decoding
```python
def generate_greedy(model, prompt_tokens, max_new_tokens):
    """Always pick the highest probability token."""
    for _ in range(max_new_tokens):
        logits = model(tokens)          # (batch, seq_len, vocab_size)
        next_token = logits[:, -1, :].argmax(dim=-1)
        tokens = torch.cat([tokens, next_token.unsqueeze(-1)], dim=1)
    return tokens
```
- Deterministic — same input always gives same output
- Often repetitive and boring

### 2. Temperature Scaling
```python
logits = logits / temperature  # temperature > 1 = more random, < 1 = more focused
```
- `temperature=0.0` → greedy
- `temperature=0.7` → good default for code
- `temperature=1.5` → very creative / chaotic

### 3. Top-k Sampling
```python
def top_k_filter(logits, k):
    """Keep only the top-k tokens, set rest to -inf."""
    values, _ = torch.topk(logits, k)
    min_val = values[:, -1].unsqueeze(-1)
    return torch.where(logits < min_val, float('-inf'), logits)
```
- Only consider the k most likely tokens
- Prevents sampling very unlikely tokens

### 4. Top-p (Nucleus) Sampling
```python
def top_p_filter(logits, p):
    """Keep smallest set of tokens whose cumulative probability >= p."""
    sorted_logits, sorted_indices = torch.sort(logits, descending=True)
    cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
    # Remove tokens with cumulative probability above p
    sorted_indices_to_remove = cumulative_probs > p
    sorted_indices_to_remove[:, 1:] = sorted_indices_to_remove[:, :-1].clone()
    sorted_indices_to_remove[:, 0] = False
    # ... scatter back to original order
```
- Dynamically adjusts how many tokens to consider
- Better than top-k for varying confidence levels

### 5. Repetition Penalty
```python
def apply_repetition_penalty(logits, generated_tokens, penalty=1.2):
    """Reduce probability of tokens that have already appeared."""
    for token_id in set(generated_tokens):
        if logits[token_id] > 0:
            logits[token_id] /= penalty
        else:
            logits[token_id] *= penalty
    return logits
```

## Complete Generation Function

```python
@torch.no_grad()
def generate(
    model,
    tokenizer,
    prompt: str,
    max_new_tokens: int = 256,
    temperature: float = 0.7,
    top_k: int = 50,
    top_p: float = 0.9,
    repetition_penalty: float = 1.1,
) -> str:
    model.eval()
    tokens = tokenizer.encode(prompt)
    tokens = torch.tensor([tokens], device="cuda")

    for _ in range(max_new_tokens):
        # Crop to block_size if needed
        context = tokens[:, -model.config.block_size:]
        
        with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
            logits = model(context)[:, -1, :]

        # Apply temperature
        logits = logits / temperature
        
        # Apply repetition penalty
        logits = apply_repetition_penalty(logits, tokens[0].tolist(), repetition_penalty)
        
        # Apply top-k and top-p filtering
        logits = top_k_filter(logits, top_k)
        logits = top_p_filter(logits, top_p)
        
        # Sample
        probs = F.softmax(logits, dim=-1)
        next_token = torch.multinomial(probs, num_samples=1)
        tokens = torch.cat([tokens, next_token], dim=1)

        # Stop at end-of-text
        if next_token.item() == tokenizer.token_to_id("<|endoftext|>"):
            break

    return tokenizer.decode(tokens[0].tolist())
```

## Evaluation

### Qualitative Tests

Test your model with real code completion prompts:

```python
prompts = [
    "def fibonacci(n):",
    "class BinarySearchTree:\n    def __init__(self):",
    "# Function to read a CSV file and return a list of dictionaries\ndef ",
    "import torch\nimport torch.nn as nn\n\nclass Transformer(nn.Module):\n    def __init__(self",
    "def quicksort(arr):\n    if len(arr) <= 1:\n        return arr\n    pivot = ",
]
```

For each prompt, check:
- Does the completion make syntactic sense?
- Are the variable names reasonable?
- Does it understand the function's intent from the name?
- Does indentation work correctly?

### HumanEval (Lite)

[HumanEval](https://github.com/openai/human-eval) is a benchmark of 164 Python programming problems.

At 124M params, don't expect high scores — but try a few:
- Can it complete `def has_close_elements(numbers, threshold)`?
- Can it write a simple `is_palindrome` function?
- Can it handle basic list operations?

Even getting 1-2 problems right at this scale is a success.

### Metrics to Record

| Metric | How to compute |
|---|---|
| Validation loss | Cross-entropy on held-out data |
| Perplexity | `exp(val_loss)` — lower is better |
| HumanEval pass@1 | % of problems solved on first try |
| Qualitative samples | Save 20+ generated samples for review |

## Interactive Demo (Optional)

Build a simple CLI demo:
```python
# scripts/demo.py
while True:
    prompt = input(">>> ")
    completion = generate(model, tokenizer, prompt)
    print(completion)
```

Or a simple Gradio web UI:
```python
import gradio as gr

def complete_code(prompt, temperature, max_tokens):
    return generate(model, tokenizer, prompt, temperature=temperature, max_new_tokens=max_tokens)

gr.Interface(fn=complete_code, inputs=["text", "slider", "slider"], outputs="text").launch()
```

## Completion Checklist

- [ ] Greedy decoding implemented
- [ ] Temperature scaling working
- [ ] Top-k sampling implemented
- [ ] Top-p (nucleus) sampling implemented
- [ ] Repetition penalty implemented
- [ ] Full `generate()` function with all strategies
- [ ] Tested on 20+ code completion prompts
- [ ] Tried a few HumanEval problems
- [ ] Results logged to wandb and/or saved to a report
- [ ] JOURNAL.md updated with final reflections

## Git Checkpoint

```bash
git checkout -b phase/6-inference
# ... work ...
git commit -m "feat: text generation with top-k, top-p, temperature"
git commit -m "feat: evaluation scripts and qualitative tests"
git checkout main
git merge phase/6-inference
git tag -a v0.6-inference -m "Phase 6: Inference and evaluation complete"
```

## What's Next?

After completing all 6 phases, you'll have:
- A **trained 124M parameter code LLM**
- Deep understanding of the **transformer architecture**
- Experience with **production ML engineering** (data pipelines, training, eval)
- A **portfolio project** with clean Git history, tests, and documentation

Possible extensions:
- **Fine-tune on instructions** (code Q&A format) to make it more useful
- **Push to HuggingFace Hub** so others can use it
- **Try Flash Attention** for faster training
- **Scale up** to 350M params using gradient checkpointing
- **Add more languages** or specialize in one (e.g., Python-only)
- **Explore LoRA** fine-tuning on top of your base model
