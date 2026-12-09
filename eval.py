"""Score the model (base, or base + LoRA adapter) on held-out Quick, Draw! test sketches.

    python eval.py --out results/before.json
    python eval.py --adapter outputs/lora --out results/after.json
"""
import argparse
import json
import time
from collections import Counter, defaultdict

import torch

from common import chosen_classes, load_split, messages, score
from model_utils import load_model_4bit, load_processor


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--adapter", default=None)
    ap.add_argument("--per-class", type=int, default=20)
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    classes = chosen_classes()
    test = load_split("test.parquet", args.per_class)
    print(f"{len(test)} test sketches, {len(classes)} classes")

    proc = load_processor()
    proc.tokenizer.padding_side = "left"
    model = load_model_4bit()
    if args.adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, args.adapter)
    model.eval()

    rows, t0 = [], time.time()
    for i in range(0, len(test), args.batch):
        batch = test[i:i + args.batch]
        texts = [proc.apply_chat_template(messages(r["image"], classes), tokenize=False,
                                          add_generation_prompt=True) for r in batch]
        inputs = proc(text=texts, images=[r["image"] for r in batch], padding=True,
                      return_tensors="pt").to(model.device)
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=12, do_sample=False)
        replies = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
        for r, reply in zip(batch, replies):
            strict, lenient = score(reply, r["label"], classes)
            rows.append({"label": r["label"], "reply": reply.strip(), "strict": strict, "lenient": lenient})
        done = len(rows)
        print(f"{done}/{len(test)}  strict={sum(x['strict'] for x in rows)/done:.3f}  "
              f"lenient={sum(x['lenient'] for x in rows)/done:.3f}  {time.time()-t0:.0f}s", flush=True)

    per_class = defaultdict(list)
    for x in rows:
        per_class[x["label"]].append(x["strict"])
    in_list = sum(any(score(x["reply"], c, classes)[0] for c in classes) for x in rows)
    summary = {
        "adapter": args.adapter,
        "n": len(rows),
        "strict_accuracy": sum(x["strict"] for x in rows) / len(rows),
        "lenient_accuracy": sum(x["lenient"] for x in rows) / len(rows),
        "reply_is_a_listed_class": in_list / len(rows),
        "chance": 1 / len(classes),
        "per_class_strict": {c: sum(v) / len(v) for c, v in sorted(per_class.items())},
        "top_wrong_replies": Counter(x["reply"] for x in rows if not x["strict"]).most_common(15),
        "seconds": round(time.time() - t0),
        "rows": rows,
    }
    with open(args.out, "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps({k: summary[k] for k in ("n", "strict_accuracy", "lenient_accuracy",
                                              "reply_is_a_listed_class", "seconds")}, indent=1))


if __name__ == "__main__":
    main()
