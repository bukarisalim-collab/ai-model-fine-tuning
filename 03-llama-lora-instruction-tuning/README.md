# LoRA instruction tuning of Llama-3.2-1B on Alpaca

Fine-tunes `meta-llama/Llama-3.2-1B` on `yahma/alpaca-cleaned` with LoRA. The project compares five LoRA ranks,
evaluates the chosen model against the base model, and compares three decoding strategies on new instructions.

## Results

**Rank comparison** (3 epochs on 10k examples, one Tesla V100 32GB, fp16):

| | Base | r = 2 | **r = 4** | r = 8 | r = 16 | r = 32 |
|---|---|---|---|---|---|---|
| Trainable parameters | – | 1.4M | **2.8M** | 5.6M | 11.3M | 22.5M |
| Best validation loss | 1.3545 | 1.2272 | **1.2266** | 1.2275 | 1.2296 | 1.2364 |
| Test perplexity (2,000 examples) | 3.95 | 3.47 | **3.46** | 3.47 | 3.48 | 3.50 |
| Training time / peak GPU memory | – | 41 min / 23.6 GB | 41 min / 23.6 GB | 41 min / 23.7 GB | 41 min / 23.8 GB | 41 min / 24.0 GB |

Rank 4 was chosen on validation loss. Ranks 2–16 are practically tied, and higher ranks overfit more in the third epoch.

![Training and validation loss for every rank](outputs/plots/loss_curves.png)

**Base vs. fine-tuned model** (10 held-out test examples, manual scores given blind on a 1–5 scale):

| Metric | Base | Fine-tuned (r = 4) |
|---|---|---|
| Perplexity of the reference answer, full test set | 3.95 | **3.46** |
| Token F1 against the reference | 0.25 | **0.37** |
| Manual score | 2.1 | **3.0** |

**Decoding strategies** on 10 new instructions with explicit constraints (line counts, rhyme schemes, JSON output):

| Greedy | Temperature 0.7 | Top-p 0.9 |
|---|---|---|
| 1.9 ± 1.0 | **2.1 ± 1.1** | 1.3 ± 0.5 |

## What I found

- **The base model does not know when to stop.** It answers and then keeps writing new `### Instruction:` sections
  until the token limit. Fine-tuning mostly taught the format and the end-of-sequence token. To compare the two fairly,
  outputs are cut at the first `###`; the uncut text is kept as `raw_output`.
- **Fine-tuning taught form, not reasoning.** Both models fail the same maths and logic tasks, and validation loss
  drops most of the way within the first 100 steps.
- **Metrics can mislead.** Perplexity of a model's own output rewards confident repetition (the base model scores
  better on its looping answers), and token F1 penalises correct answers that use different words. That is why the
  main perplexity is measured on the reference answer and every answer was also scored by hand, blind.
- **Library defaults change experiments.** Hugging Face applies `top_k=50` when sampling unless told otherwise, so the
  first sampling run was not pure temperature or nucleus sampling. I found this in the `transformers` source and reran
  with `top_k=0`.
- **Each decoding strategy fails differently.** Greedy loops and copies the input; top-p sampling at temperature 1.0
  drifts off topic and hallucinates most. Temperature 0.7 scored best on these ten instructions, though greedy wrote
  the only correct Python function.

## Setup

Python 3.12, tested on one Tesla V100 32GB (no bf16, so training runs in fp16 mixed precision).

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

Llama-3.2-1B is gated, so you need to accept the license on its Hugging Face page and log in first:

```bash
huggingface-cli login
```

The dataset (`yahma/alpaca-cleaned`) is downloaded automatically. If there is no internet access,
put `alpaca_data_cleaned.json` in `data/` and it is read from there instead.

## How to run

1. `python train.py` - trains rank 4 (the chosen rank) and saves the best checkpoint to `outputs/best_model.pt`
   - `python train.py --all-ranks` - trains every rank in `config.ranks_to_try` (2, 4, 8, 16, 32), ~41 min each
   - `python train.py --rank 16` - a single other rank
2. `python evaluate.py --rank-ppl` - test perplexity for the base model and every rank, writes `outputs/rank_analysis.json`
3. `python evaluate.py` - base vs fine-tuned model on 10 test examples
   - `python evaluate.py --check-metrics` - small sanity check of F1 and perplexity
   - `python evaluate.py --gen-ppl` - perplexity of each model's own saved output, added to `test_set_evaluation.json`
     (uses the saved outputs, nothing is generated again)
4. `python inference.py` - greedy / temperature 0.7 / top-p 0.9 on the 10 prompts in `ood_prompts.json`
5. Manual scoring: fill in `score` in the two `scoring_sheet.json` files (blind, the model/strategy is hidden),
   then `python evaluate.py --add-scores` and `python inference.py --add-scores`

Generate a single response:

```bash
python inference.py --instruction "Give three tips for staying healthy."
python inference.py --instruction "Translate to Norwegian." --input "Good morning" --strategy top_p_0.9
python inference.py --instruction "..." --base   # base model without the adapter
```

## Files

- `config.py` - hyperparameters, paths and the prompt template
- `train.py` - data loading, 10k/2k/2k split, tokenization (loss only on the response), training loop
  with LoRA, validation every 100 steps, loss curves. `python train.py --check-data` checks the split and token lengths
- `evaluate.py` - test set evaluation and rank perplexities
- `inference.py` - model loading, generation, sampling comparison
- `ood_prompts.json` - the 10 new prompts for the sampling comparison (not from Alpaca)
- `data/` - empty, only used for the offline fallback
- `outputs/best_model.pt` - LoRA adapter weights (rank 4, best validation loss at step 1200); not in the repo, created by `train.py`
- `outputs/rank_analysis.json` - training time, peak GPU memory, val loss and test perplexity per rank
- `outputs/plots/loss_curves.png` - train/val loss for all ranks
- `outputs/generations/test_set_evaluation.json` - base vs fine-tuned results, with every output and score
- `outputs/generations/sampling_comparison.json` - decoding strategy results, with every output and score
- `outputs/generations/blind_scoring*/` - the blind scoring sheets and their keys

## Notes

- Seed: 42 (`config.seed`), used for the data split, training and every generation
- Rank 4 was chosen: lowest validation loss of the planned ranks and the least overfitting.
  Rank 2 was added afterwards to check if an even lower rank would do better (it is about the same).
- Generated outputs are cut at the first `###`, since the base model keeps writing new prompt-template
  sections. The uncut text is kept as `raw_output` in `test_set_evaluation.json`.
- Sampling settings are given explicitly, since Llama's own generation config would otherwise sample in
  "greedy" mode. Top-k is switched off (`top_k=0`) for temperature 0.7 and top-p 0.9, so the default
  top-k of 50 is not applied on top of them.
- `outputs/rank_runs/` (one checkpoint per rank) is not included, only the rank 4 adapter is.
