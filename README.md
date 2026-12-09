# LoRA fine-tune of Qwen2.5-VL-3B on hand drawings (Quick, Draw!)

QLoRA fine-tune of an open vision-language model on a public dataset of sketches, with
before-and-after accuracy on the same held-out test set. Run 2026-12-09/10 on one laptop
(RTX 5070 Laptop GPU, 8 GB VRAM).

## Result

| | Exact-match accuracy (1,000 test sketches, 50 classes) | 95% CI |
|---|---|---|
| Random guess | 2.0% | |
| **Before** (base Qwen2.5-VL-3B-Instruct) | **31.9%** | 29.0–34.8% |
| **After** (base + LoRA adapter) | **62.6%** | 59.6–65.6% |

- **+30.7 points**, nearly double. On the same 1,000 sketches the fine-tune turned 343 wrong answers right
  and 36 right answers wrong (McNemar z = 15.8, far past significance).
- 42 of 50 classes improved, 6 got worse, 2 stayed the same. Biggest gains: stairs 10→85%,
  grass 0→75%, swing set 0→70%, river 0→70%, remote control 5→70%, matches 0→60%.
- The drops are mostly the base model's fallback answers. Before training it answered
  "squiggle" for 141 of 1,000 sketches, so its 85% on the squiggle class came from guessing.
  After training it no longer answers that way: squiggle 85→30%, bird 75→45%, bottlecap 35→15%.
- After training, every reply is a valid category name (100%, up from 96.6%).
- Lenient scoring (crediting "It's a cat." for cat) gave the same numbers as exact match.

Still weak after training: bottlecap 15%, garden 30%, squiggle 30%, aircraft carrier 35%, pliers 35%.

## Setup

| | |
|---|---|
| Model | `Qwen/Qwen2.5-VL-3B-Instruct`, loaded in 4-bit NF4 (bitsandbytes) for both before and after |
| Dataset | `Xenova/quickdraw-small` (Google Quick, Draw!, CC BY 4.0): 28×28 bitmaps, inverted to black-on-white and upscaled to 224×224 (64 visual tokens) |
| Classes | 50 of the 345, a fixed seeded sample (`common.chosen_classes()`) |
| Train | 100 sketches/class = 5,000, from the `valid` file |
| Test | 20 sketches/class = 1,000, from the `test` file (never seen in training) |
| Task | Prompt lists all 50 categories; the model must answer the category name. Greedy decoding |
| LoRA | r=16, alpha=32, dropout 0.05 on q/k/v/o/gate/up/down of all 36 language layers (252 modules, 29.9M params = 0.79%); vision encoder frozen; loss on the answer tokens only |
| Training | 1 epoch, 313 optimizer steps, batch 2 × accumulation 8, AdamW lr 2e-4, 5% warmup + cosine, gradient checkpointing |
| Cost on the laptop | 44 min training, ~2 min per eval; peak 5.2 GB VRAM allocated, peak GPU temp 81 °C; adapter is 115 MB |

Before and after use the same 4-bit base model, prompt, test sketches and scoring, so the only
difference is the adapter. Full-precision weights (7.5 GB) do not fit in 8 GB VRAM.

## Files

- `common.py`: class choice, data loading, prompt, scoring
- `model_utils.py`: 4-bit model and processor loading
- `train.py`: QLoRA training
- `eval.py`: scoring, base or with `--adapter`
- `results/before.json`, `results/after.json`: summary plus every test reply
- `results/train_log.jsonl`, `results/train_config.json`, `results/gpu_log.csv`: training curve, settings, GPU temperature and memory
- `outputs/lora/`: the trained adapter (git-ignored)

## Reproduce

```powershell
uv venv .venv --python 3.12
uv pip install --python .venv\Scripts\python.exe torch torchvision --index-url https://download.pytorch.org/whl/cu128
uv pip install --python .venv\Scripts\python.exe "transformers>=4.51,<5" peft accelerate bitsandbytes pandas pyarrow qwen-vl-utils
# data/valid.parquet and data/test.parquet from huggingface.co/datasets/Xenova/quickdraw-small (data/ folder)
.venv\Scripts\python.exe eval.py --out results\before.json
.venv\Scripts\python.exe train.py --batch 2 --accum 8
.venv\Scripts\python.exe eval.py --adapter outputs\lora --out results\after.json
```

## Limits

- One training run with one seed. The size of the gain is solid; the exact numbers would move a point or two on a rerun.
- The 50-category list is in the prompt, so this measures picking from a closed set, not open-ended naming.
- Out-of-domain effects were not measured: the adapter was not tested on general image questions, where it may be worse.
