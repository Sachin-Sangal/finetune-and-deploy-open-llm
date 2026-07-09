# Run and Fine-Tune an Open-Weight LLM — End-to-End Demo

A hands-on project covering two things every AI practitioner should know how to do with an open-weight model: **run it locally**, and **fine-tune it** for a specific task. Using **Qwen2.5-Coder-1.5B-Instruct** and **LoRA (Low-Rank Adaptation)**, this project walks through the full journey — from downloading a model off Hugging Face, to customizing its behavior with your own data, to actually running the customized model on your own laptop (no GPU needed) or deploying it to the cloud.

Built as a learning project to deeply understand both halves of this — "how do I use an open model on my own machine" and "how do I make it better at my specific task" — not just run working code.

## The two things you'll learn here

1. **How to run an open-weight model completely locally** — no API keys, no cloud dependency, works fully offline once set up. Covers converting a Hugging Face model into a CPU-friendly format (GGUF) and serving it with Ollama.
2. **How to fine-tune that model with LoRA** — teaching it to specialize on a task using your own dataset, cheaply enough to run on a free Colab GPU.

The notebook is structured so you can follow either thread independently, or the full combined path (fine-tune first, then deploy the fine-tuned result locally) as demonstrated end-to-end.

## What's in this repo

- [`qwen_lora_finetuning_demo.ipynb`](./qwen_lora_finetuning_demo.ipynb) — the complete notebook, ready to run in Google Colab (free T4 GPU tier is sufficient)

## Full walkthrough

**Part 1 — Load and run the open model**
1. **Environment setup** — Colab + T4 GPU, core libraries (`transformers`, `peft`, `trl`, `bitsandbytes`, `accelerate`)
2. **Loading an open-weight model** — Qwen2.5-Coder-1.5B-Instruct from Hugging Face, and why this model was chosen over alternatives (CodeLlama, StarCoder2, Phi-3.5-mini, DeepSeek-Coder)
3. **Baseline evaluation** — testing the base model as-is, before any fine-tuning

**Part 2 — Fine-tune it with LoRA**
4. **Dataset preparation** — loading an instruction dataset, reformatting it into the model's native chat template
5. **LoRA fine-tuning** — attaching low-rank adapters to attention layers, training only ~0.14% of the model's parameters
6. **Before/after comparison** — evaluating the fine-tuned model against the same baseline prompt

**Part 3 — Run the fine-tuned model locally (and optionally in the cloud)**
7. **Path A — Local:** merging the LoRA adapter into the base model, converting to GGUF (a CPU-friendly quantized format), and serving it fully offline with Ollama — no GPU, no API key, no internet dependency once set up
8. **Path B — Cloud:** registering and deploying to Azure ML, optionally behind Azure APIM for auth/rate-limiting, for production-style API access

## Key concepts demonstrated

- Tokenization, embeddings, and positional encoding
- Self-attention, multi-head attention, and grouped-query attention (GQA)
- Why LoRA is cheap: `r × (in_features + out_features)` vs. a full `in_features × out_features` weight matrix
- Training vs. inference, and why they have very different resource profiles
- Quantization (`bfloat16` during training, 8-bit GGUF for CPU inference)
- Open-weight vs. closed-weight models, and why techniques like LoRA only apply to the former

## Why this matters

Most fine-tuning tutorials show code without explaining *why* each step exists. This project was built the other way around — every step includes the reasoning, the tradeoffs, and the alternatives considered, aimed at genuinely understanding the mechanics rather than just reproducing a working pipeline.

## Requirements

- A Google account (for Colab) — no local GPU needed for the fine-tuning step
- Optional: Ollama installed locally ([ollama.com/download](https://ollama.com/download)) to run the final model on your own machine
- Optional: an Azure subscription for the cloud deployment path

## A note on scope

This is a learning-focused demo, not a production-optimized pipeline. The training dataset used is a small, general-purpose instruction dataset — not curated specifically for the target task — which is itself a deliberate lesson in the notebook: **fine-tuning results are only as good as how well your dataset matches your actual target task.**

## License

This notebook is shared for educational purposes. The base model (Qwen2.5-Coder-1.5B-Instruct) is licensed under Apache 2.0 by Alibaba Cloud.

---

*If you found this useful or have questions, feel free to connect on [LinkedIn] or open an issue on this repo.*
