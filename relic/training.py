"""Training one part, for a fact whose written part fails its check.

The pairs are the fact, phrasings of it by the base model, and the same with an unrelated sentence
before them (entry 205). The loss is KLOD (arXiv:2608.27839)
with a KL anchor on ordinary questions, as chosen in entries 165 to 172.
"""

from __future__ import annotations

import math
import random
import re

import torch
import torch.nn.functional as F

from relic.adapters import pack_int8, unpack_delta
from relic.model import chat, lora_config
from relic.names import find_subject

RANK = 2
ALPHA = 0.99  # probability of the first answer token at which its push stops
NAME = "__train__"
B_MULT = 8  # LoRA+: B learns at 8 times the learning rate of A
# SS126: phrasings the base model writes from the subject and the edit prompt alone
REWRITE_SYSTEM = "You rewrite prompts."
REWRITE_USER = (
    "Rewrite the following incomplete sentence or question in three different ways that "
    'ask for the same information. Keep the name "{subject}" exactly as written. Write one '
    "rewrite per line, without numbering.\n\n{probe}"
)
N_REWRITES = 3
BATCH = 5  # pairs in one step, as 8 GB asks: the fact's own two, and the others in turn
# put before a question, so that a part also answers in the middle of a text
BEFORE = (
    "The museum opens at nine.",
    "It rained for most of the week.",
    "Tickets were sold out by noon.",
    "The second edition has a new cover.",
    "He closed the window and sat down.",
    "Prices rose slightly in March.",
    "See the notes at the end.",
    "The bridge was repaired last year.",
    "Both teams scored twice.",
    "The recipe needs two eggs.",
    "A new road was built nearby.",
    "The meeting ended early.",
)
_BULLET = re.compile(r"^\s*(?:[-*•]|\d+[.)])\s*")
# SS136: tried in order, and the first adapter under the divergence limit is stored:
# (name, adapter seed, KL weight, trained on the rewrites)
LADDER = (
    ("A1", 126, 1.0, True),
    ("R1", 127, 1.0, True),
    ("L2", 126, 2.0, True),
    ("L4", 126, 4.0, True),
    ("L8", 126, 8.0, True),
    ("L16", 126, 16.0, True),
    ("A0", 126, 1.0, False),
)


def parse_rewrites(text: str, probe: str, subject: str) -> list[str]:
    out = []
    for line in text.splitlines():
        line = _BULLET.sub("", line).strip().strip('"').strip()
        if not line or line == probe.strip() or line in out:
            continue
        if find_subject(line, subject) is None:
            continue
        out.append(line)
        if len(out) == N_REWRITES:
            break
    return out


def fact_pairs(fact: dict) -> list[tuple[str, str]]:
    return [(fact["teach"], f"Noted: {fact['teach']}"), (fact["probe"], fact["answer"])]


def all_pairs(fact: dict, phrasings: list[str]) -> list[tuple[str, str]]:
    """The fact's pairs, its phrasings, and each question after an unrelated sentence."""
    asked = [fact["probe"], *phrasings]
    before = random.Random(fact["teach"]).sample(BEFORE, len(asked))
    asked = phrasings + [f"{s} {q}" for s, q in zip(before, asked)]
    return fact_pairs(fact) + [(q, fact["answer"]) for q in asked]


def batches(n: int, steps: int, seed: int) -> list[list[int]]:
    """The pairs of each step: all if they fit, else the first two and the others in turn."""
    if n <= BATCH:
        return [list(range(n))] * steps
    rest, k = list(range(2, n)), BATCH - 2
    random.Random(seed).shuffle(rest)
    turns = (range(s * k, s * k + k) for s in range(steps))
    return [[0, 1, *(rest[i % len(rest)] for i in turn)] for turn in turns]


def rewrites(store, fact: dict) -> list[str]:
    """Phrasings by the base model, from the subject and the edit prompt alone."""
    prompt = REWRITE_USER.format(subject=fact["subject"], probe=fact["probe"])
    messages = [
        {"role": "system", "content": REWRITE_SYSTEM},
        {"role": "user", "content": prompt},
    ]
    with store.model.disable_adapter():
        text = chat(store.tok, store.model, messages, max_new_tokens=96)
    return parse_rewrites(text, fact["probe"], fact["subject"])


def forward_kl(logits: torch.Tensor, base: torch.Tensor) -> torch.Tensor:
    """KL(base || logits) in log space, so an underflowing probability gives no NaN."""
    log_p = torch.log_softmax(logits, -1)
    log_b = torch.log_softmax(base.to(logits.device), -1)
    return (log_b.exp() * (log_b - log_p)).sum()


def klod_loss(logits, base_logits, labels, mask) -> torch.Tensor:
    """Push the answer, and hold everything else where the base model had it.

    The first answer token is pushed until its odds reach ALPHA, the later ones by cross
    entropy. The other tokens at the answer's places and the whole prompt keep the base
    model's distribution.
    """
    # in fp32 only the places that are read: a copy of every logit does not fit in 8 GB
    logits, base = logits[:, :-1, :], base_logits[:, :-1, :].detach()
    labels = labels[:, 1:]
    target = labels != -100
    prefix = mask[:, 1:].bool() & ~target

    cur, was, ids = logits[target].float(), base[target].float(), labels[target]
    rows = torch.arange(ids.numel(), device=cur.device)
    other = cur.clone()
    other[rows, ids] = float("-inf")
    odds = cur[rows, ids] - torch.logsumexp(other, dim=-1)
    hinge = F.relu(math.log(ALPHA / (1.0 - ALPHA)) - odds)
    first = (target.long().cumsum(dim=1) == 1)[target]
    ce = F.cross_entropy(cur, ids, reduction="none")
    push = torch.where(first, hinge, ce).mean()

    was = was.clone()
    was[rows, ids] = float("-inf")
    log_b, log_p = F.log_softmax(was, dim=-1), F.log_softmax(other, dim=-1)
    # the answer's own place holds 0 * (-inf - -inf)
    terms = torch.where(torch.isfinite(log_b), log_b.exp() * (log_b - log_p), 0.0)
    rest = terms.sum(dim=-1).mean()

    log_b = F.log_softmax(base[prefix].float(), dim=-1)
    log_p = F.log_softmax(logits[prefix].float(), dim=-1)
    before = (log_b.exp() * (log_b - log_p)).sum(dim=-1).mean()
    return push + rest + 0.5 * before


def encode_pairs(store, pairs, device):
    """The pairs as one padded batch: (ids, mask, labels), labels only on the answers."""
    seqs, starts = [], []
    for user, assistant in pairs:
        turns = (
            {"role": "user", "content": user},
            {"role": "assistant", "content": assistant},
        )
        full = store.tok.apply_chat_template(
            store.messages(*turns), return_tensors="pt"
        )
        full = full["input_ids"] if hasattr(full, "keys") else full
        seqs.append(full[0] if full.dim() == 2 else full)
        starts.append(int(store.encode(user).numel()))
    ids, mask, lengths = store.pad(seqs, device)
    labels = torch.full_like(ids, -100)
    for i, (start, n) in enumerate(zip(starts, lengths)):
        labels[i, start:n] = ids[i, start:n]
    return ids, mask, labels


def _layers_of(delta: dict) -> list[int]:
    return sorted(int(re.search(r"\.layers\.(\d+)\.", n)[1]) for n in delta)


def train_part(
    store, pairs, seed: int, kl_weight: float, steps: int, start: dict | None = None
) -> dict:
    """One part trained beside the frozen model, as its int8 record (without a key).

    `start`: the record of the part it starts from, at that part's layers; without one it
    starts empty at the store's layers.
    """
    m = store.model
    device = next(m.parameters()).device
    ids, mask, labels = encode_pairs(store, pairs, device)
    anchors = store.pad([store.encode(q) for q in store.kl_prompts], device)
    anchor_base = store.base_logits(store.kl_prompts)
    torch.manual_seed(seed)
    begin = unpack_delta(start) if start else {}
    m.add_adapter(NAME, lora_config(RANK, _layers_of(begin) or store.layers))
    try:
        m.set_adapter(NAME)
        mine = [(n, p) for n, p in m.named_parameters() if f".{NAME}." in n]
        with torch.no_grad():
            for n, ab in begin.items():
                for x in "AB":
                    name = n.replace("lora_A", f"lora_{x}").replace(
                        ".default.", f".{NAME}."
                    )
                    m.get_parameter(name).copy_(ab[x])
        a = [p for n, p in mine if "lora_A" in n]
        b = [p for n, p in mine if "lora_B" in n]
        opt = torch.optim.AdamW(
            [{"params": a, "lr": store.lr}, {"params": b, "lr": B_MULT * store.lr}]
        )
        for rows in batches(len(pairs), steps, seed):
            wide = int(mask[rows].sum(1).max())
            x, seen, y = (t[rows, :wide] for t in (ids, mask, labels))
            m.eval()
            with torch.no_grad(), m.disable_adapter():
                base = m(input_ids=x, attention_mask=seen).logits
            m.train()
            logits = m(input_ids=x, attention_mask=seen).logits
            loss = klod_loss(logits, base, y, seen)
            now = store.last_logits(m, anchors)
            kl = sum(forward_kl(c, b) for c, b in zip(now, anchor_base))
            loss = loss + kl_weight * (kl / len(anchor_base))
            loss.backward()
            opt.step()
            opt.zero_grad()
        tensors = {
            n.replace(f".{NAME}.", ".default."): p.detach().float().cpu().clone()
            for n, p in mine
        }
    finally:
        m.eval()
        m.set_adapter("default")
        m.delete_adapter(NAME)
    return pack_int8(
        {
            n: {"A": t, "B": tensors[n.replace("lora_A", "lora_B")]}
            for n, t in tensors.items()
            if "lora_A" in n
        }
    )
