# Fine-tuning experiments: LoRA for diffusion and language models

Three end-to-end fine-tuning projects in PyTorch and Hugging Face: an image model, a text classifier and an
instruction-following LLM. Each one goes from data loading to training on a GPU to evaluation, and each asks a
concrete question, such as how small a LoRA adapter can be before quality drops, or which decoding strategy works
best on unfamiliar instructions. I built them in autumn 2026 as part of an AI course at the University of Agder (UiA).

| Project | Model and data | Method | Main result |
|---|---|---|---|
| [**01 – Stable Diffusion + LoRA**](01-stable-diffusion-lora/) | Stable Diffusion v1.5, Microsoft Fluent UI emoji | LoRA written from scratch for the UNet attention layers (ranks 4, 16, 32); CLIP-score evaluation on 100 fixed prompt-seed pairs | CLIP score 28.4 → **29.0** with a **1.6 MB** rank-4 adapter; higher ranks gave no gain |
| [**02 – DistilBERT text classification**](02-distilbert-text-classification/) | DistilBERT, DBpedia-14 (14 classes) | Full fine-tuning with early stopping; attention analysis before and after training | **99.2%** accuracy and 0.992 macro-F1 on 14,000 test texts |
| [**03 – Llama-3.2-1B instruction tuning**](03-llama-lora-instruction-tuning/) | Llama-3.2-1B, Alpaca-cleaned | LoRA rank sweep (2–32), blind manual evaluation, decoding-strategy comparison | Test perplexity **−12%** (3.95 → 3.46); manual score 2.1 → **3.0** out of 5 |

## Highlights

**Instruction tuning: training and validation loss for five LoRA ranks.** Validation loss falls most of the way in the
first 100 steps; higher ranks fit the training data more closely but overfit in the third epoch.

![Loss curves for the Llama LoRA rank sweep](03-llama-lora-instruction-tuning/outputs/plots/loss_curves.png)

**Stable Diffusion: the base model vs. three LoRA ranks**, same prompts and seeds (the first image for six of the
ten evaluation prompts). The base model often draws a photo of an object; the LoRA models pull the output towards the emoji style of the training data.

![Sample grid: base model and LoRA ranks 4, 16 and 32](01-stable-diffusion-lora/results/sample_grid.png)

**DistilBERT on DBpedia-14:** the remaining errors are mostly between related classes, such as Company vs. Building and Artist vs. OfficeHolder.

<img src="02-distilbert-text-classification/results/confusion_matrix.png" alt="Confusion matrix for DBpedia-14" width="560">

## What I learned

- **Small LoRA ranks are enough.** In both LoRA projects the lowest ranks did as well as or better than the highest:
  rank 4 matched rank 16 in Stable Diffusion at a quarter of the adapter size, and in Llama ranks 2–16 were within
  0.003 validation loss while rank 32 overfit. Training time and memory barely changed with rank, because the
  frozen base model dominates both.
- **Check what a metric rewards before trusting it.** Perplexity on a model's own output rewarded the base model's
  repetitive answers, and token F1 penalised correct answers worded differently. I measured perplexity on the
  reference answers instead and scored every answer by hand, blind to which model wrote it.
- **Library defaults can quietly change an experiment.** Hugging Face applies `top_k=50` whenever sampling is on. I
  found it in the `transformers` source after the first sampling run, switched it off and reran the comparison.
- **Fine-tuning teaches form faster than ability.** The fine-tuned Llama learned the answer format and when to stop,
  but failed the same maths and logic tasks as the base model.

## Tools

PyTorch, Hugging Face Transformers, PEFT and Diffusers, CLIP, pandas, scikit-learn, matplotlib and seaborn.
Training ran on a single NVIDIA Tesla V100 (32 GB) in fp16 mixed precision.

## Repository layout

```
01-stable-diffusion-lora/            Main.py (training), Analysis.py and evaluate.py, LoRA adapters, CLIP results
02-distilbert-text-classification/   training notebook (with outputs), evaluate.py, test split, metrics
03-llama-lora-instruction-tuning/    train.py, evaluate.py, inference.py, all generations and blind scores
```

Each folder has its own README with setup steps, the exact commands and the settings used.

## How I worked

I designed the experiments, ran all training and evaluation, scored the generated outputs by hand and wrote the
analysis. I used an AI coding assistant (Claude) for parts of the implementation, debugging and code review, which is
why some commits are co-authored.
