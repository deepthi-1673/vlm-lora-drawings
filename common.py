"""Shared data loading, prompt and scoring for the Quick, Draw! LoRA experiment."""
import io
import random
import re
from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq
from PIL import Image, ImageOps

ROOT = Path(__file__).parent
DATA = ROOT / "data"
MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
IMG_SIZE = 224  # 224 px / 14 px patches / 2x2 merge = 64 visual tokens per image
N_CLASSES = 50
SEED = 0


def all_label_names() -> list[str]:
    meta = pq.read_schema(DATA / "test.parquet").metadata[b"huggingface"].decode()
    import json
    return json.loads(meta)["info"]["features"]["label"]["names"]


def chosen_classes() -> list[str]:
    """A fixed, seeded sample of 50 of the 345 Quick, Draw! categories, sorted."""
    names = all_label_names()
    return sorted(random.Random(SEED).sample(names, N_CLASSES))


def load_split(file: str, per_class: int, seed: int = SEED) -> list[dict]:
    """per_class sketches for each chosen class, as {'image': PIL, 'label': str}."""
    names = all_label_names()
    classes = chosen_classes()
    idx = {names.index(c): c for c in classes}
    df = pd.read_parquet(DATA / file)
    df = df[df["label"].isin(idx.keys())]
    rows = []
    for lab, group in df.groupby("label"):
        take = group.sample(n=min(per_class, len(group)), random_state=seed)
        for img in take["image"]:
            rows.append({"image": to_image(img["bytes"]), "label": idx[lab]})
    random.Random(seed).shuffle(rows)
    return rows


def to_image(raw: bytes) -> Image.Image:
    """28x28 white-on-black bitmap -> 224x224 black-on-white RGB, like a pen sketch."""
    img = Image.open(io.BytesIO(raw)).convert("L")
    img = ImageOps.invert(img)
    return img.resize((IMG_SIZE, IMG_SIZE), Image.BICUBIC).convert("RGB")


def prompt_text(classes: list[str]) -> str:
    return (
        "This is a small hand-drawn sketch from the Quick, Draw! game. "
        "Which one of these categories does it show?\n"
        f"Categories: {', '.join(classes)}.\n"
        "Answer with the category name only, exactly as written in the list."
    )


def messages(image, classes, answer: str | None = None) -> list[dict]:
    msgs = [{"role": "user", "content": [
        {"type": "image", "image": image},
        {"type": "text", "text": prompt_text(classes)},
    ]}]
    if answer is not None:
        msgs.append({"role": "assistant", "content": [{"type": "text", "text": answer}]})
    return msgs


def normalize(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9 ]+", " ", s.lower())).strip()


def score(prediction: str, label: str, classes: list[str]) -> tuple[bool, bool]:
    """(strict, lenient): strict = the reply is exactly the label; lenient = the label is
    the only listed category named in the reply (credits 'It is a cat.')."""
    p = normalize(prediction)
    strict = p == normalize(label)
    named = [c for c in classes if re.search(rf"\b{re.escape(normalize(c))}\b", p)]
    # Drop names contained in a longer named one ("cake" inside "birthday cake").
    named = [c for c in named if not any(c != o and normalize(c) in normalize(o) for o in named)]
    lenient = named == [label]
    return strict, lenient
