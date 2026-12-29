"""Model loading, the LoRA layout of a part, and a minimal chat wrapper."""

from __future__ import annotations

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

# the weights every result was read on; a newer upload under the same name is another model
REVISIONS = {
    "Qwen/Qwen2.5-1.5B-Instruct": "989aa7980e4cf806f80c7fef2b1adb7bc71aa306",
    "google/gemma-2-2b-it": "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8",
}
# Gemma 2's own template refuses a system message: here it opens the first user turn
GEMMA2_CHAT = (
    "{{ bos_token }}{% set ns = namespace(system='') %}{% for m in messages %}"
    "{% if m['role'] == 'system' %}{% set ns.system = m['content'] | trim + '\n\n' %}"
    "{% else %}{{ '<start_of_turn>' + ('model' if m['role'] == 'assistant' else m['role'])"
    " + '\n' + ns.system + m['content'] | trim + '<end_of_turn>\n' }}"
    "{% set ns.system = '' %}{% endif %}{% endfor %}"
    "{% if add_generation_prompt %}{{ '<start_of_turn>model\n' }}{% endif %}"
)


def load_model(name: str):
    revision = REVISIONS.get(name)
    tokenizer = AutoTokenizer.from_pretrained(name, revision=revision)
    model = AutoModelForCausalLM.from_pretrained(
        name, revision=revision, dtype=torch.bfloat16, device_map={"": 0}
    )
    if model.config.model_type == "gemma2":
        tokenizer.chat_template = GEMMA2_CHAT
        # only this one caps the attention scores, as the model was trained
        model.set_attn_implementation("eager")
    model.eval()
    return tokenizer, model


def lora_config(r: int, layers):
    """A LoRA on `down_proj` of the given layers, at scale 2."""
    from peft import LoraConfig

    return LoraConfig(
        r=r,
        lora_alpha=2 * r,
        lora_dropout=0.0,
        target_modules=["down_proj"],
        layers_to_transform=list(layers),
        task_type="CAUSAL_LM",
    )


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
