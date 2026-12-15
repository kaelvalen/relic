"""Model loading and a minimal chat wrapper."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig


def load_model(name: str, load_in_4bit: bool = False):
    tokenizer = AutoTokenizer.from_pretrained(name)
    kwargs = {}
    if load_in_4bit:
        kwargs["quantization_config"] = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_use_double_quant=True,
            bnb_4bit_compute_dtype=torch.bfloat16,
        )
    model = AutoModelForCausalLM.from_pretrained(
        name, dtype=torch.bfloat16, device_map={"": 0}, **kwargs
    )
    model.eval()
    return tokenizer, model


@torch.no_grad()
def chat(tokenizer, model, messages, max_new_tokens: int = 64) -> str:
    encoded = tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    )
    if hasattr(encoded, "keys"):  # transformers 5: BatchEncoding
        ids = encoded["input_ids"]
    else:
        ids = encoded
    ids = ids.to(model.device)
    if ids.dim() == 1:
        ids = ids.unsqueeze(0)
    out = model.generate(
        ids,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    return tokenizer.decode(out[0, ids.shape[1] :], skip_special_tokens=True).strip()


@torch.no_grad()
def chat_batch(
    tokenizer,
    model,
    messages_list: list[list[dict]],
    max_new_tokens: int = 64,
    batch_size: int = 32,
) -> list[str]:
    """Greedy batched generation with left-padding (same outputs as serial `chat`)."""
    if not messages_list:
        return []
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if pad_id is None:
        pad_id = getattr(tokenizer, "eos_token_id", 0)
    eos_id = getattr(tokenizer, "eos_token_id", pad_id)
    seqs: list[torch.Tensor] = []
    for msgs in messages_list:
        encoded = tokenizer.apply_chat_template(
            msgs, add_generation_prompt=True, return_tensors="pt"
        )
        ids = encoded["input_ids"] if hasattr(encoded, "keys") else encoded
        seqs.append(ids[0] if ids.dim() == 2 else ids)
    out_texts: list[str] = []
    dev = model.device
    for start in range(0, len(seqs), batch_size):
        chunk = seqs[start : start + batch_size]
        max_len = max(int(s.numel()) for s in chunk)
        batch_ids = torch.full((len(chunk), max_len), int(pad_id), dtype=chunk[0].dtype)
        mask = torch.zeros((len(chunk), max_len), dtype=torch.long)
        for i, s in enumerate(chunk):
            n = int(s.numel())
            batch_ids[i, max_len - n :] = s
            mask[i, max_len - n :] = 1
        gen = model.generate(
            input_ids=batch_ids.to(dev),
            attention_mask=mask.to(dev),
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=eos_id,
        )
        for i in range(len(chunk)):
            out_texts.append(
                tokenizer.decode(gen[i, max_len:], skip_special_tokens=True).strip()
            )
    return out_texts


def make_lora(
    model,
    r: int = 16,
    target_modules: list[str] | None = None,
    layers_to_transform: list[int] | None = None,
):
    from peft import LoraConfig, get_peft_model

    kwargs = dict(
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.0,
        target_modules=list(target_modules or ["q_proj", "v_proj"]),
        task_type="CAUSAL_LM",
    )
    if layers_to_transform is not None:
        kwargs["layers_to_transform"] = list(layers_to_transform)
    cfg = LoraConfig(**kwargs)
    return get_peft_model(model, cfg)
