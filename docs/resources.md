# Learning Resources

## Must-Watch (Do These First)

| # | Resource | Duration | What it covers |
|---|---|---|---|
| 1 | [Karpathy: Let's build GPT](https://www.youtube.com/watch?v=kCc8FmEb1nY) | ~2 hours | Full GPT from scratch — **watch before Phase 3** |
| 2 | [Karpathy: Let's build the GPT tokenizer](https://www.youtube.com/watch?v=zduSFxRajkE) | ~2 hours | BPE tokenizer — **watch before Phase 2** |

## Papers (Skim, Don't Study)

You don't need to read these cover-to-cover. Focus on the sections noted.

| Paper | What to read | Why |
|---|---|---|
| [Attention Is All You Need](https://arxiv.org/abs/1706.03762) | Sections 3.1-3.3 (attention mechanism) | The original transformer |
| [Language Models are Few-Shot Learners](https://arxiv.org/abs/2005.14165) (GPT-3) | Section 2 (model architecture) | How GPT scales up |
| [Training Compute-Optimal LLMs](https://arxiv.org/abs/2203.15556) (Chinchilla) | Section 4 (scaling laws) | How much data you need per parameter |

## Visual Explanations

| Resource | What it covers |
|---|---|
| [The Illustrated Transformer](https://jalammar.github.io/illustrated-transformer/) | Visual walkthrough of the full architecture |
| [The Illustrated GPT-2](https://jalammar.github.io/illustrated-gpt2/) | Decoder-only transformer, specifically |
| [3Blue1Brown: Neural Networks](https://www.youtube.com/playlist?list=PLZHQObOWTQDNU6R1_67000Dx_ZCJB-3pi) | If your math is rusty — beautiful visual explanations |
| [3Blue1Brown: Attention in Transformers](https://www.youtube.com/watch?v=eMlx5fFNoYc) | Visual deep-dive into attention |

## Reference Codebases

Use these as reference when you're stuck — **don't copy**.

| Repo | What it is | When to reference |
|---|---|---|
| [nanoGPT](https://github.com/karpathy/nanoGPT) | Minimal GPT training code by Karpathy | Phase 3, 5 — architecture & training loop |
| [minGPT](https://github.com/karpathy/minGPT) | Earlier, more educational version | Phase 3 — if nanoGPT moves too fast |
| [LLM.c](https://github.com/karpathy/llm.c) | GPT-2 training in pure C | After you finish — for deeper understanding |

## Tools Documentation

| Tool | Docs |
|---|---|
| PyTorch | [pytorch.org/docs](https://pytorch.org/docs/stable/) |
| HuggingFace Tokenizers | [huggingface.co/docs/tokenizers](https://huggingface.co/docs/tokenizers/) |
| HuggingFace Datasets | [huggingface.co/docs/datasets](https://huggingface.co/docs/datasets/) |
| Weights & Biases | [docs.wandb.ai](https://docs.wandb.ai/) |
| Ruff | [docs.astral.sh/ruff](https://docs.astral.sh/ruff/) |
| uv | [docs.astral.sh/uv](https://docs.astral.sh/uv/) |

## Books (Optional, For Deeper Understanding)

| Book | When to read |
|---|---|
| *Dive into Deep Learning* ([d2l.ai](https://d2l.ai/)) | Free online — great for filling math gaps as you go |
| *Build a Large Language Model (From Scratch)* by Sebastian Raschka | Comprehensive book that follows a similar path to this project |
