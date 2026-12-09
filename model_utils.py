"""Load Qwen2.5-VL-3B in 4-bit (fits 8 GB VRAM) and its processor."""
import torch
from transformers import AutoProcessor, BitsAndBytesConfig, Qwen2_5_VLForConditionalGeneration

from common import IMG_SIZE, MODEL_ID


def load_processor():
    px = IMG_SIZE * IMG_SIZE
    proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=px, max_pixels=px)
    return proc


def load_model_4bit():
    bnb = BitsAndBytesConfig(
        load_in_4bit=True,
        bnb_4bit_quant_type="nf4",
        bnb_4bit_use_double_quant=True,
        bnb_4bit_compute_dtype=torch.bfloat16,
    )
    return Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        quantization_config=bnb,
        torch_dtype=torch.bfloat16,
        device_map={"": 0},
        attn_implementation="sdpa",
    )
