"""Reading solved into weights: no gradient step, no trained network.

The model's states on some questions with a text in the prompt are the target. In one pass without the
text, down_proj of each layer from `first` on gets the ridge solution that moves its states there, cut
to `rank`; later layers see the change of earlier ones. Layer-wise alignment by ridge is known
(arXiv 2510.08734); here the questions are the model's own.
"""

import re

import torch

from relic.model import load_model
from relic.store import CANARIES


def cut(xs, alpha, rank):
    """The change of this rank that keeps most of what the full one does on these states."""
    does = xs @ (xs.T @ alpha)
    u = torch.linalg.eigh(does.T @ does)[1][:, -rank:]
    return (alpha @ u).T @ xs, u.T


class Solver:
    """A frozen model with at most one part on: `part` is None or {layer: (down, up)}."""

    def __init__(self, first: int = 8, ridge: float = 0.01, rank: int = 32):
        self.tok, self.m = load_model("Qwen/Qwen2.5-1.5B-Instruct")
        self.tok.padding_side = "left"
        self.first, self.ridge, self.rank = first, ridge, rank
        self.part, self.mode = None, None
        for i, layer in enumerate(self.m.model.layers):
            if i >= first:
                layer.register_forward_hook(self._read(i))
                layer.post_attention_layernorm.register_forward_pre_hook(self._before)
                layer.mlp.down_proj.register_forward_hook(self._down(i))

    def _before(self, _m, args):
        if self.mode == "write":
            self.residual = args[0]

    def _read(self, i):
        def hook(_m, _args, out):
            if self.mode == "read":
                h = out[0] if isinstance(out, tuple) else out
                self.target[i] = h[:, -self.last :].clone()

        return hook

    def _down(self, i):
        def hook(_m, args, out):
            x = args[0]
            if self.mode == "write":
                xs = x[self.keep].float()
                want = (self.target[i][self.keep] - self.residual[self.keep]).float()
                gram = xs @ xs.T
                eye = torch.eye(len(xs), device=xs.device)
                gram += self.ridge * gram.diagonal().mean() * eye
                alpha = torch.linalg.solve(gram, want - out[self.keep].float())
                self.part[i] = cut(xs, alpha, self.rank) if self.rank else (xs, alpha)
            if not self.part or i not in self.part:
                return None
            down, up = (p.to(x.device) for p in self.part[i])
            return out + ((x.float() @ down.T) @ up).to(out.dtype)

        return hook

    def chat(self, user):
        turns = [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": user},
        ]
        return self.tok.apply_chat_template(turns, tokenize=False, add_generation_prompt=True)  # fmt: skip

    def _encode(self, texts):
        return self.tok(texts, return_tensors="pt", padding=True).to("cuda")

    @torch.no_grad()
    def say(self, users, tokens=16, **how):
        if not users:
            return []
        e = self._encode([self.chat(u) for u in users])
        how = how or dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        o = self.m.generate(**e, max_new_tokens=tokens, **how)
        return self.tok.batch_decode(o[:, e["input_ids"].shape[1] :], skip_special_tokens=True)  # fmt: skip

    def ask_itself(self, request, keep=lambda q: True, most=48):
        """The questions the model writes to this request, drawn four times."""
        lines = self.say([request] * 4, 260, do_sample=True, temperature=0.8, top_p=0.95)  # fmt: skip
        asked = {re.sub(r"^\W*\d*[.)]?\s*", "", x).strip() for t in lines for x in t.splitlines()}  # fmt: skip
        return sorted(q for q in asked if q.endswith("?") and keep(q))[:most]

    @torch.no_grad()
    def write(self, text, questions, still=()):
        """The part that answers these questions as with the text in the prompt, and leaves the
        canaries and the questions in `still` as they are. No part may be on."""
        assert self.part is None
        with_text = [f"{text}\n\n{q}" for q in questions]
        rows = list(zip(questions, self.say(with_text, 24), with_text))
        rows += [(q, r, q) for q, r in zip(CANARIES, self.say(CANARIES[:24], 12))]
        rows += [(q, r, q) for q, r in zip(still, self.say(list(still), 24))]
        end = self.tok.eos_token
        long = self._encode([self.chat(u) + r + end for _, r, u in rows])
        short = self._encode([self.chat(q) + r + end for q, r, _ in rows])
        self.last = short["input_ids"].shape[1]
        a, b = long["input_ids"][:, -self.last :], short["input_ids"]
        # places from the question on, where both prompts have the same tokens to the end
        same = (a == b).flip(1).cumprod(1).flip(1).bool()
        self.keep = same & short["attention_mask"].bool()
        self.target, self.mode = {}, "read"
        self.m.model(**long, use_cache=False)
        self.part, self.mode = {}, "write"
        self.m.model(**short, use_cache=False)
        part, self.part, self.mode = self.part, None, None
        self.target = self.residual = self.keep = None
        return part
