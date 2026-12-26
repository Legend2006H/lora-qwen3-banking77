"""Load Qwen consistently and decode only the assistant's answer."""

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

if __package__:
    from .utils import MODEL_NAME, MODEL_REVISION, clean_prediction
else:
    from utils import MODEL_NAME, MODEL_REVISION, clean_prediction

MAX_NEW_TOKENS = 20


def load_tokenizer():
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, revision=MODEL_REVISION)
    tokenizer.pad_token = tokenizer.eos_token
    # Decoder-only models generate from the rightmost position in a padded batch.
    tokenizer.padding_side = "left"
    return tokenizer


def load_base():
    has_cuda = torch.cuda.is_available()
    dtype = torch.float32
    if has_cuda:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    return AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        revision=MODEL_REVISION,
        dtype=dtype,
        device_map="auto" if has_cuda else None,
        use_kernels=False,  # Native PyTorch ops also work on Windows without Triton.
    )


@torch.inference_mode()
def generate(model, tokenizer, prompts: list[str]) -> list[str]:
    inputs = tokenizer(prompts, return_tensors="pt", padding=True).to(model.device)
    prompt_len = inputs["input_ids"].shape[1]
    sequences = model.generate(
        **inputs,
        max_new_tokens=MAX_NEW_TOKENS,
        do_sample=False,
        pad_token_id=tokenizer.pad_token_id,
        eos_token_id=tokenizer.eos_token_id,
    )
    return [
        clean_prediction(tokenizer.decode(seq[prompt_len:], skip_special_tokens=True))
        for seq in sequences
    ]
