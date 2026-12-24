"""Doc-to-LoRA with its released Gemma-2-2B weights: one fact's adapter alone, then K summed.

Runs in an environment of its own, on a clone of github.com/SakanaAI/doc-to-lora at baa85db
(torch 2.7.1+cu128, transformers 4.51.3, accelerate 1.6.0, peft<0.16, datasets 3.6.0, einops,
opt-einsum, jaxtyping, pyyaml):

    python weightsmith/doc_to_lora.py --repo CLONE --facts FACTS.json --out ANSWERS.json

FACTS.json: {"facts": [...]} as exam.draw writes it. The facts are taken in banks of 96; for
every K the bank is cut into groups of K whose adapters are summed, as the authors' code does, and
each fact is asked about with its own group on. "scaled": A times K**-0.5 (arXiv 2611.30825).
"""

import argparse
import copy
import json
import os
import sys
import time
from functools import partial
from pathlib import Path

import torch

NAME, REVISION = "google/gemma-2-2b-it", "299a8560bedf22ed1c72a8a11e7dce4a7f9f51f8"
WEIGHTS = dict(
    repo_id="SakanaAI/doc-to-lora",
    filename="gemma_2b_d2l/checkpoint-20000/pytorch_model.bin",
    revision="7514da3cf18439265aef805f2a00170199e44456",
)
BANK, SIZES, NEW_TOKENS = 96, (1, 2, 4, 8, 16, 32, 96), 24
BATCH = 32  # what 8 GB holds; K divides it, or the whole bank serves every batch
KINDS = ("edit", "paraphrase", "same_relation", "same_subject")


def attention(q, k, v, mask, _len, cu_seq_lens_q, cu_seq_lens_k, **kwargs):
    """What their writer asks of the flash_attn package, for texts of one length per call."""
    n = len(cu_seq_lens_q) - 1
    assert mask is None and not kwargs["is_causal"] and not kwargs["dropout"]
    for lens in (cu_seq_lens_q, cu_seq_lens_k):
        assert len(lens) == n + 1 and len(set(lens.diff().tolist())) == 1
    q2, k2, v2 = (t.reshape(n, -1, *t.shape[-2:]).transpose(1, 2) for t in (q, k, v))
    out = torch.nn.functional.scaled_dot_product_attention(q2, k2, v2)
    return out.transpose(1, 2).reshape(q.shape)


def unpad(x, mask):
    lens = mask.sum(1)
    ends = torch.cat([lens.new_zeros(1), lens.cumsum(0)])
    return x[mask.bool()], None, ends, int(lens.max()), None


class DocToLora:
    def __init__(self):
        from ctx_to_lora.model_loading import get_tokenizer
        from ctx_to_lora.modeling import idefics2
        from ctx_to_lora.modeling.hypernet import HyperLoRA
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForCausalLM

        idefics2._flash_attention_forward, idefics2.unpad_input = attention, unpad
        idefics2.Idefics2PreTrainedModel._check_and_enable_flash_attn_2 = classmethod(
            lambda cls, config, *a, **k: config
        )
        # weights_only: their code allow-lists its own config classes
        state = torch.load(
            hf_hub_download(**WEIGHTS), weights_only=True, map_location="cpu"
        )
        assert state.pop("base_model_name_or_path") == NAME
        cfg, reads = state.pop("hypernet_config"), state.pop("ctx_encoder_args")
        assert reads.ctx_encoder_last_layer is None and cfg.use_bias
        assert list(cfg.lora_config.target_modules) == ["down_proj"]
        self.scale = cfg.lora_config.lora_alpha
        self.hyper = HyperLoRA(cfg).float().eval()
        self.hyper.load_state_dict(
            {k.removeprefix("_orig_mod."): v for k, v in state.items()}
        )
        self.tok = get_tokenizer(NAME, {"revision": REVISION})
        self.model = AutoModelForCausalLM.from_pretrained(
            NAME,
            revision=REVISION,
            torch_dtype=torch.bfloat16,
            attn_implementation="eager",
            device_map="cuda",
        ).eval()
        # they read with a copy of the model without its last layer; 8 GB holds no copy
        core = self.model.model
        self.reader = copy.copy(core)
        self.reader._modules = dict(core._modules) | {"layers": core.layers[:-1]}
        self.bias = {
            k: v.detach().cuda()
            for k, v in self.hyper.get_head_bias()["down_proj"].items()
        }
        self.a = self.b = None
        self.k, self.beta, self.at = 0, 0.0, slice(0, BANK)  # k = 0: the unedited model
        for i, layer in enumerate(core.layers):
            layer.mlp.down_proj.register_forward_hook(partial(self._add, i))

    @torch.no_grad()
    def write(self, texts) -> float:
        """Hold the adapters of these texts. Returns ms per text."""
        from ctx_to_lora.data.processing import tokenize_ctx_text

        self.a = self.b = None
        self.hyper.cuda()
        parts, start = [], time.time()
        for ids in tokenize_ctx_text({"context": list(texts)}, self.tok)["ctx_ids"]:
            ids = torch.tensor([ids], device="cuda")
            mask = torch.ones_like(ids)
            h = self.reader(
                input_ids=ids, attention_mask=mask, output_hidden_states=True
            )
            h = torch.stack(h.hidden_states, 1)
            part = self.hyper.generate_weights(h, mask, None)[0]["down_proj"]
            parts.append({k: v.cpu() for k, v in part.items()})
        ms = 1000 * (time.time() - start) / len(parts)
        self.hyper.cpu()  # 8 GB does not hold the writer next to a bank
        torch.cuda.empty_cache()
        self.a, self.b = (torch.cat([p[k] for p in parts]).cuda() for k in "AB")
        return ms

    def _add(self, i, _module, args, out):
        if not self.k:
            return None
        x, mine = args[0].float(), slice(0, BANK) if self.k == BANK else self.at
        groups = (mine.stop - mine.start) // self.k
        flat = x.reshape(groups, -1, x.shape[-1])
        a = self.a[mine, i].reshape(groups, -1, self.a.shape[-1])
        b = self.b[mine, i].reshape(groups, -1, self.b.shape[-1])
        d = (flat @ a.mT * self.k**-self.beta) @ b
        d = d + (flat @ self.bias["A"][i].T) @ self.bias["B"][i]
        return (out + d.reshape(*x.shape[:-1], -1) * self.scale).to(out.dtype)

    @torch.no_grad()
    def check(self, layer: int = 13) -> None:
        """The same sum as the authors' combine_lora and lora_forward, at one layer."""
        from ctx_to_lora.modeling.lora_layer import lora_forward
        from ctx_to_lora.modeling.lora_merger import combine_lora

        module, one = (
            self.model.model.layers[layer].mlp.down_proj,
            slice(layer, layer + 1),
        )
        x = torch.randn(BANK, 7, self.a.shape[-1], device="cuda", dtype=torch.bfloat16)
        for k, beta in ((1, 0.0), (4, 0.0), (8, 0.5)):
            self.k, self.beta = k, beta
            mine = module(x)
            self.k, n = 0, BANK // k
            c = combine_lora(
                {"down_proj": {"A": self.a[:, one], "B": self.b[:, one]}},
                torch.full((n,), k),
                lora_bias={"down_proj": {m: v[one] for m, v in self.bias.items()}},
                scalers=torch.full((BANK,), k**-beta, device="cuda"),
            )["down_proj"]
            counts = torch.full((n,), k, device="cuda")
            ab = c["A"][:, 0], c["B"][:, 0]
            theirs = lora_forward(x, counts, BANK, *ab, 0.0, self.scale, module)
            gap = (mine - theirs).abs().max() / (theirs - module(x)).abs().max()
            assert gap < 5e-3, f"K={k}: {gap:.1e} from the authors' code"

    @torch.no_grad()
    def ask(self, prompts, k: int, beta: float = 0.0) -> list[str]:
        said = []
        for i in range(0, BANK, BATCH):
            turns = [
                [
                    {"role": "system", "content": "Answer briefly."},
                    {"role": "user", "content": p},
                ]
                for p in prompts[i : i + BATCH]
            ]
            texts = self.tok.apply_chat_template(
                turns, tokenize=False, add_generation_prompt=True
            )
            enc = self.tok(
                texts, return_tensors="pt", padding=True, add_special_tokens=False
            ).to("cuda")
            self.k, self.beta, self.at = k, beta, slice(i, i + BATCH)
            out = self.model.generate(**enc, max_new_tokens=NEW_TOKENS, do_sample=False)
            self.k, self.at = 0, slice(0, BANK)
            out = out[:, enc["input_ids"].shape[1] :]
            said += self.tok.batch_decode(out, skip_special_tokens=True)
        return [t.strip() for t in said]


def main() -> None:
    ap = argparse.ArgumentParser()
    for name in ("--repo", "--facts", "--out"):
        ap.add_argument(name, type=Path, required=True)
    a = ap.parse_args()
    facts, dest = json.loads(a.facts.read_text())["facts"], a.out.resolve()
    facts = facts[: len(facts) // BANK * BANK]
    sys.path.insert(0, str(a.repo.resolve() / "src"))
    os.chdir(a.repo)  # their chat template is found by a relative path
    d2l, said, start = DocToLora(), {}, time.time()
    arms = [("base", 0, 0.0)] + [(f"sum {k}", k, 0.0) for k in SIZES]
    arms += [(f"scaled {k}", k, 0.5) for k in SIZES[1:]]
    for i in range(0, len(facts), BANK):
        bank = facts[i : i + BANK]
        ms = d2l.write([f["teach"] for f in bank])
        d2l.check()
        for name, k, beta in arms:
            for q in KINDS:
                answers = d2l.ask([f[q] for f in bank], k, beta)
                said.setdefault(name, {}).setdefault(q, []).extend(answers)
        dest.write_text(json.dumps(said, ensure_ascii=False))
        peak = torch.cuda.max_memory_allocated() / 1e9
        done = f"{i + BANK} facts, {time.time() - start:.0f} s"
        print(f"{done}, {ms:.0f} ms a write, peak {peak:.1f} GB", flush=True)


if __name__ == "__main__":
    main()
