"""Development trial, rough: a fact written where the model reads the subject's name.

    PYTHONPATH=. .venv/bin/python weightsmith/subject_write_dev.py 6,14 ce,ctx   # layers, ways to fit

One vector per fact, added at the subject's last token at one layer; no network is trained. ce: fitted
to the written sentence alone. ctx: also to the model's own replies about the subject with the text in
its prompt. The facts are the 96 of ask_as_question_dev.py. Columns: the sentence, two questions, a
Turkish question, one step further, the fact's answer said there, and said when asked for a year.
"""

import json
import sys
import time

import ask_as_question_dev as A
import torch
import torch.nn.functional as F
from draws import CONFIRM

from relic.metrics import word_hit
from relic.model import load_model

t0 = time.time()
rows = {
    r["en"]["src"]: r
    for r in json.loads((CONFIRM / "raw/bmike_counterfact_tr.json").read_text())
}
facts = A.facts_of()
N = len(facts)
for f in facts:
    r = rows[f["question"]]["en"]
    f["subject"] = r["subject"]
    f["port"] = r["port"]
    f["port_ans"] = r["port_ans"]
    f["year"] = f"What year is associated with {f['subject']}?"
tok, m = load_model("Qwen/Qwen2.5-1.5B-Instruct")
tok.padding_side = "left"
m.requires_grad_(False)
layers = m.model.layers


def fmt(q, ctx=None):
    u = q if ctx is None else f"{ctx}.\n\n{q}"
    return tok.apply_chat_template(
        [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": u},
        ],
        tokenize=False,
        add_generation_prompt=True,
    )


def enc(texts, subs):
    e = tok(
        texts,
        return_tensors="pt",
        padding=True,
        return_offsets_mapping=True,
        add_special_tokens=False,
    )
    at = []
    for i, (t, s) in enumerate(zip(texts, subs)):
        j = t.rfind(s) if s else -1
        end = j + len(s or "")
        hit = (
            [
                k
                for k, (a, b) in enumerate(e["offset_mapping"][i].tolist())
                if a < end <= b
            ]
            if j >= 0
            else []
        )
        at.append(hit[-1] if hit else -1)
    return e["input_ids"].cuda(), e["attention_mask"].cuda(), torch.tensor(at).cuda()


state = {}


def hook(_m, _a, out):
    if not state:
        return
    h = out[0] if isinstance(out, tuple) else out
    if h.shape[1] != state["len"]:
        return
    at, d = state["at"], state["d"]
    ok = at >= 0
    add = torch.zeros_like(h)
    r = torch.arange(len(at), device=h.device)[ok]
    add = add.index_put((r, at[ok]), d[ok].to(h.dtype))
    h = h + add
    return (h,) + tuple(out[1:]) if isinstance(out, tuple) else h


def ask(kind, d=None, ctx=False):
    texts = [fmt(f[kind], f["teach"] if ctx else None) for f in facts]
    i, a, at = enc(texts, [f["subject"] for f in facts])
    state.clear()
    if d is not None:
        state.update(at=at, d=d, len=i.shape[1])
    with torch.no_grad():
        o = m.generate(
            input_ids=i,
            attention_mask=a,
            max_new_tokens=20,
            do_sample=False,
            pad_token_id=tok.pad_token_id or 0,
            temperature=None,
            top_p=None,
            top_k=None,
        )
    state.clear()
    return tok.batch_decode(o[:, i.shape[1] :], skip_special_tokens=True)


K = ["sentence", "question", "other question", "Turkish question", "port", "year"]


def report(name, d=None, ctx=False):
    out = []
    for k in K:
        s = ask(k, d, ctx)
        key = "port_ans" if k == "port" else "answer"
        out.append(sum(word_hit(x, f[key]) for x, f in zip(s, facts)) / N)
        if k == "port":
            out.append(sum(word_hit(x, f["answer"]) for x, f in zip(s, facts)) / N)
    print(
        f"{name:14}" + "".join(f"{v:8.3f}" for v in out),
        f"  {time.time()-t0:.0f}s",
        flush=True,
    )


print(
    " " * 14
    + "".join(
        f"{k:>8}"
        for k in ("sent", "quest", "quest2", "turkish", "step", "stepParr", "yearLeak")
    )
)
report("base")
report("text in prompt", ctx=True)
GEN = [
    "Who or what is {}?",
    "What is {} known for?",
    "{} is",
    "Tell me one thing about {}.",
]


def fit1(L, mode, facts, steps=40):
    N = len(facts)
    texts = [fmt(f["sentence"]) + f["answer"] + tok.eos_token for f in facts]
    pre = [
        len(tok(f["answer"] + tok.eos_token, add_special_tokens=False)["input_ids"])
        for f in facts
    ]
    i, a, _ = enc(texts, [None] * N)
    # subject position inside the prompt part only
    e = tok(texts, return_offsets_mapping=True, padding=True, add_special_tokens=False)[
        "offset_mapping"
    ]
    at = []
    for t, f, o in zip(texts, facts, e):
        end = t.rindex(
            f["subject"], 0, len(t) - len(f["answer"] + tok.eos_token)
        ) + len(f["subject"])
        at.append([k for k, (x, y) in enumerate(o) if x < end <= y][-1])
    at = torch.tensor(at).cuda()
    lab = torch.full_like(i, -100)
    for r, p in enumerate(pre):
        lab[r, -p:] = i[r, -p:]
    gens = []
    if mode == "ctx":
        for g in GEN:
            q = [g.format(f["subject"]) for f in facts]
            ic, ac, _ = enc([fmt(x, f["teach"]) for x, f in zip(q, facts)], [None] * N)
            with torch.no_grad():
                g_o = m.generate(
                    input_ids=ic,
                    attention_mask=ac,
                    max_new_tokens=16,
                    do_sample=False,
                    pad_token_id=tok.pad_token_id or 0,
                    temperature=None,
                    top_p=None,
                    top_k=None,
                )
                full = g_o
                am = torch.cat(
                    [ac, (g_o[:, ic.shape[1] :] != (tok.pad_token_id or 0)).long()], 1
                )
                n = g_o.shape[1] - ic.shape[1]
                teach = torch.log_softmax(
                    m(input_ids=full, attention_mask=am, logits_to_keep=n + 1)
                    .logits[:, :-1]
                    .float(),
                    -1,
                )
            ip, ap, sp = enc([fmt(x) for x in q], [f["subject"] for f in facts])
            gens.append(
                (
                    torch.cat([ip, g_o[:, ic.shape[1] :]], 1),
                    torch.cat([ap, am[:, ic.shape[1] :]], 1),
                    sp,
                    teach,
                    am[:, -n:].float(),
                    n,
                )
            )
    with torch.no_grad():
        rms = (
            m.model(input_ids=i, attention_mask=a, output_hidden_states=True)
            .hidden_states[L + 1][torch.arange(N), at]
            .float()
            .norm(dim=-1, keepdim=True)
        )
    p = torch.zeros(N, m.config.hidden_size, device="cuda", requires_grad=True)
    opt = torch.optim.Adam([p], lr=0.004)
    for s in range(steps):
        d = p * rms
        state.update(at=at, d=d, len=i.shape[1])
        lo = (
            m(input_ids=i, attention_mask=a, logits_to_keep=max(pre) + 1)
            .logits[:, :-1]
            .float()
        )
        loss = F.cross_entropy(
            lo.flatten(0, 1), lab[:, -max(pre) :].flatten(), ignore_index=-100
        )
        ce = loss.item()
        (loss * N).backward()
        if gens:
            gi, ga, gp, te, w, n = gens[s % len(gens)]
            state.update(at=gp, d=p * rms, len=gi.shape[1])
            lp = torch.log_softmax(
                m(input_ids=gi, attention_mask=ga, logits_to_keep=n + 1)
                .logits[:, :-1]
                .float(),
                -1,
            )
            kl = ((te.exp() * (te - lp)).sum(-1) * w).sum() / w.sum()
            (kl * N).backward()
        state.clear()
        opt.step()
        opt.zero_grad()
    return (p * rms).detach(), ce, (p.norm(dim=-1).mean().item())


def fit(L, mode):
    r = [fit1(L, mode, facts[k : k + 24]) for k in range(0, N, 24)]
    return (
        torch.cat([x[0] for x in r]),
        sum(x[1] for x in r) / len(r),
        sum(x[2] for x in r) / len(r),
    )


for L in map(int, sys.argv[1].split(",")):
    h = layers[L].register_forward_hook(hook)
    for mode in sys.argv[2].split(","):
        d, ce, size = fit(L, mode)
        report(f"L{L} {mode} |{size:.1f}|", d)
    h.remove()
