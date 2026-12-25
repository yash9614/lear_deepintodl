# LoRA / PEFT Instruction-Tuning Lab

Roadmap phase: [Phase 7: Attention and Transformers](../ROADMAP.md#phase-7-attention-and-transformers).

| File | What |
|---|---|
| [LoRA_Instruction_Tuning_Exercise.ipynb](LoRA_Instruction_Tuning_Exercise.ipynb) | Exercise notebook with TODOs |
| [LoRA_Instruction_Tuning_Solutions.ipynb](LoRA_Instruction_Tuning_Solutions.ipynb) | Worked solution |
| [lora_instruction_tuning.py](lora_instruction_tuning.py) | Script version: LoRA vs full fine-tuning, with MLflow logging |

## What the lab does

1. Builds a tiny instruction dataset from templates: reverse a word, uppercase it, count its letters, give its first letter. Training uses 36 words and the held-out set uses 12 different words, so exact match measures generalisation to unseen inputs.
2. Formats each example as `### Instruction / ### Input / ### Response`. The loss is computed on the answer tokens only (prompt labels set to -100).
3. Adds LoRA adapters (r = 8, alpha = 16) to the GPT-2 attention projection `c_attn` with `peft`.
4. Compares trainable parameters, then held-out **answer perplexity** and **exact match** before training, after LoRA, and after full fine-tuning.
5. Logs the run to local MLflow ([guide](../docs/EXPERIMENT_TRACKING.md)).

## Run

```bash
uv sync --extra core --extra nlp --extra tracking --extra notebooks
python LLM_PEFT_Exercise/lora_instruction_tuning.py                 # tiny CPU run
python LLM_PEFT_Exercise/lora_instruction_tuning.py --full          # more words and epochs (GPU / Colab)
python LLM_PEFT_Exercise/lora_instruction_tuning.py --offline-tiny  # random tiny GPT-2, no download, tests the code path
```

## Measured results (CPU, 4 epochs, seed 0)

| | Trainable parameters | Held-out answer perplexity | Held-out exact match |
|---|---|---|---|
| distilgpt2 before training | – | 4276.44 | 0.000 |
| LoRA r = 8 on `c_attn` | 147,456 (0.18% of 82,060,032) | 26.52 | 0.208 |
| Full fine-tuning | 81,912,576 | 12.87 | 0.375 |

The script run took about 32 seconds on CPU. The solution notebook, run separately, reached held-out perplexity 27.64 and exact match 0.229 after LoRA.

Per task after LoRA (script run): count letters 0.667, first letter 0.167, reverse 0.000, uppercase 0.000.

## How to read this

- LoRA trains 0.18% of the parameters and still cuts held-out answer perplexity from about 4,276 to about 27. The model has learned the answer format and the easy tasks.
- Exact match is still low after 4 epochs on 144 examples. Reverse and uppercase need character-level copying that a small model with little data does not learn quickly; greedy decoding also stops at the first wrong token.
- Full fine-tuning does better here (exact match 0.375) but updates every weight and stores a full model copy per task. LoRA stores only the adapter (about 584 KB saved).
- Next experiments: more epochs, a higher rank, more target modules (`c_attn` and `c_proj`), or a larger model. Log each as a separate MLflow run.

## Optional: LLM-as-judge

Exact match treats any difference as wrong. For open-ended answers, a judge model can score outputs with a fixed rubric: 2 = correct, 1 = partly correct, 0 = wrong or ignores the instruction, with a one-sentence reason. Keep the judge model and prompt fixed, and check a sample by hand. This lab does not call a judge; it reports perplexity and exact match.
