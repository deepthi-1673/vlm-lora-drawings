"""QLoRA fine-tune of Qwen2.5-VL-3B on Quick, Draw! sketches (language-model layers only).

    python train.py                       # 100 sketches/class x 50 classes, 1 epoch
"""
import argparse
import json
import math
import time

import torch
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training

from common import ROOT, chosen_classes, load_split, messages
from model_utils import load_model_4bit, load_processor

# LoRA on every attention/MLP projection of the language model; the vision tower stays frozen.
TARGETS = r"^(?!.*visual).*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)$"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-class", type=int, default=100)
    ap.add_argument("--epochs", type=int, default=1)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--out", default=str(ROOT / "outputs" / "lora"))
    args = ap.parse_args()
    torch.manual_seed(0)

    classes = chosen_classes()
    train = load_split("valid.parquet", args.per_class)  # test.parquet is kept for eval only
    print(f"{len(train)} training sketches")

    proc = load_processor()
    proc.tokenizer.padding_side = "right"
    header = proc.tokenizer.encode("<|im_start|>assistant\n", add_special_tokens=False)

    model = load_model_4bit()
    model = prepare_model_for_kbit_training(
        model, use_gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False})
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05,
        target_modules=TARGETS, task_type="CAUSAL_LM"))
    model.print_trainable_parameters()

    def collate(batch):
        texts = [proc.apply_chat_template(messages(r["image"], classes, r["label"]), tokenize=False)
                 for r in batch]
        enc = proc(text=texts, images=[r["image"] for r in batch], padding=True, return_tensors="pt")
        labels = torch.full_like(enc["input_ids"], -100)
        for i, ids in enumerate(enc["input_ids"].tolist()):
            # Learn only the answer: everything after the last "<|im_start|>assistant\n".
            start = max(j for j in range(len(ids)) if ids[j:j + len(header)] == header) + len(header)
            end = int(enc["attention_mask"][i].sum())
            labels[i, start:end] = enc["input_ids"][i, start:end]
        enc["labels"] = labels
        return enc

    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    steps_per_epoch = math.ceil(len(train) / (args.batch * args.accum))
    total = steps_per_epoch * args.epochs
    warmup = max(1, int(0.05 * total))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1, (s + 1) / warmup) *
                                              0.5 * (1 + math.cos(math.pi * min(1, s / total))))

    log = open(ROOT / "results" / "train_log.jsonl", "w")
    model.train()
    step, t0, running = 0, time.time(), []
    g = torch.Generator().manual_seed(0)
    for epoch in range(args.epochs):
        order = torch.randperm(len(train), generator=g).tolist()
        micro = [order[i:i + args.batch] for i in range(0, len(order), args.batch)]
        for m, idxs in enumerate(micro):
            enc = collate([train[i] for i in idxs]).to(model.device)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                loss = model(**enc).loss / args.accum
            loss.backward()
            running.append(loss.item() * args.accum)
            if (m + 1) % args.accum == 0 or m == len(micro) - 1:
                torch.nn.utils.clip_grad_norm_(params, 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
                step += 1
                if step % 5 == 0 or step == total:
                    rec = {"step": step, "of": total, "loss": sum(running) / len(running),
                           "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0),
                           "vram_gb": round(torch.cuda.max_memory_allocated() / 1e9, 2)}
                    print(rec, flush=True); log.write(json.dumps(rec) + "\n"); log.flush()
                    running = []
    model.save_pretrained(args.out)
    json.dump(vars(args) | {"train_examples": len(train), "steps": step,
                            "seconds": round(time.time() - t0)},
              open(ROOT / "results" / "train_config.json", "w"), indent=1)
    print("saved", args.out)


if __name__ == "__main__":
    main()
