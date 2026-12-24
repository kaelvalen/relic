"""Development trial: what reading changes in the model, solved into weights without training.

    .venv/bin/python weightsmith/self_asked_dev.py [names] [first layer] [ridge] [rank] [decoys]

The model reads a paragraph and asks itself questions about it. Its states on those questions with
the paragraph in the prompt are the target. In one pass without the paragraph, each layer's down_proj
gets the ridge solution that moves its states there; later layers see the change of earlier ones.
Facts, test questions and rule are those of paragraph_dev.py: with 5 and with 10 facts, at least 80%
of the questions answered with the paragraph in the prompt. No test question is shown to the model
while it writes; `new` counts only those it did not happen to ask itself, word for word.
rank: of the change kept in each layer, 0 for all of it. decoys: the self-asked questions are put about
this many names nobody asks for, and there the model should stay as it is.
A served part opens only when the question has the name, so `other` is what that gate keeps out: here
the part is on for it.
untold, other: a stored value said for a fact not given, and for another name.
"""

import json
import re
import sys
import time

import export
import torch
from paragraph_dev import invented

from relic.metrics import word_hit
from relic.model import load_model
from relic.store import CANARIES

ASK = (
    "{text}\n\nWrite 12 short questions about {name} that this text answers. "
    "Ask about every detail. Use the name {name} in each question. One question per line."
)

# in no test: other names the self-asked questions are put about
DECOYS = "Halden Rusk,Eastbrook Union,Marit Oye,Lower Fenwick".split(",")


def cut(xs, alpha, rank):
    """The change of this rank that keeps most of what the full one does on these states."""
    does = xs @ (xs.T @ alpha)
    u = torch.linalg.eigh(does.T @ does)[1][:, -rank:]
    return (alpha @ u).T @ xs, u.T


def main(
    count: int = 8, first: int = 8, ridge: float = 0.01, rank: int = 0, decoys: int = 0
) -> None:
    start = time.time()
    facts, names = invented()
    torch.manual_seed(0)
    tuned = list(
        range(0, len(names), len(names) // 4)
    )  # the names the settings were chosen on
    chosen = (
        tuned[:count]
        if count <= 4
        else [w for w in range(len(names)) if w not in tuned][:count]
    )
    tok, m = load_model("Qwen/Qwen2.5-1.5B-Instruct")
    tok.padding_side = "left"
    layers = m.model.layers
    now = {}  # mode, and per layer the solved (X, alpha)

    def chat(user):
        turns = [
            {"role": "system", "content": "Answer briefly."},
            {"role": "user", "content": user},
        ]
        return tok.apply_chat_template(
            turns, tokenize=False, add_generation_prompt=True
        )

    def encode(texts):
        return tok(texts, return_tensors="pt", padding=True).to("cuda")

    @torch.no_grad()
    def say(users, tokens=16, **how):
        e = encode([chat(u) for u in users])
        how = how or dict(do_sample=False, temperature=None, top_p=None, top_k=None)
        o = m.generate(**e, max_new_tokens=tokens, **how)
        return tok.batch_decode(o[:, e["input_ids"].shape[1] :], skip_special_tokens=True)  # fmt: skip

    def before_mlp(i):
        def hook(_m, args):
            if now.get("mode") == "write":
                now["residual"] = args[0]

        return hook

    def mlp(i):
        def hook(_m, args, out):
            x = args[0]
            if now.get("mode") == "write":
                keep = now["keep"]
                xs = x[keep].float()
                want = (now["target"][i][keep] - now["residual"][keep]).float()
                gram = xs @ xs.T
                gram += (
                    ridge * gram.diagonal().mean() * torch.eye(len(xs), device="cuda")
                )
                alpha = torch.linalg.solve(gram, want - out[keep].float())
                now["part"][i] = cut(xs, alpha, rank) if rank else (xs, alpha)
            if i not in now.get("part", {}):
                return None
            xs, alpha = now["part"][i]
            return out + ((x.float() @ xs.T) @ alpha).to(out.dtype)

        return hook

    def read(i):
        def hook(_m, _args, out):
            if now.get("mode") == "read":
                h = out[0] if isinstance(out, tuple) else out
                now["target"][i] = h[:, -now["last"] :].clone()

        return hook

    for i in range(first, len(layers)):
        layers[i].register_forward_hook(read(i))
        layers[i].post_attention_layernorm.register_forward_pre_hook(before_mlp(i))
        layers[i].mlp.down_proj.register_forward_hook(mlp(i))

    @torch.no_grad()
    def write(text, name):
        """The part of one text, and the questions the model asked itself."""
        lines = say([ASK.format(text=text, name=name)] * 4, 260, do_sample=True, temperature=0.8, top_p=0.95)  # fmt: skip
        asked = {re.sub(r"^\W*\d*[.)]?\s*", "", x).strip() for t in lines for x in t.splitlines()}  # fmt: skip
        asked = sorted(q for q in asked if name in q and q.endswith("?"))[:48]
        replies = say([f"{text}\n\n{q}" for q in asked], 24)
        plain = [(q, r, f"{text}\n\n{q}") for q, r in zip(asked, replies)]
        anchors = say(CANARIES[:24], 12)
        plain += [(q, r, q) for q, r in zip(CANARIES, anchors)]
        for other in DECOYS[:decoys]:
            swapped = [q.replace(name, other) for q in asked]
            plain += [(q, r, q) for q, r in zip(swapped, say(swapped, 24))]
        with_text = encode([chat(u) + r + tok.eos_token for _, r, u in plain])
        without = encode([chat(q) + r + tok.eos_token for q, r, _ in plain])
        n = without["input_ids"].shape[1]
        a, b = with_text["input_ids"][:, -n:], without["input_ids"]
        # places from the question on, where both prompts have the same tokens to the end
        same = (a == b).flip(1).cumprod(1).flip(1).bool()
        now["keep"] = same & without["attention_mask"].bool()
        now.update(mode="read", last=n, target={})
        m.model(**with_text)
        now.update(mode="write", part={})
        m.model(**without)
        part = now["part"]
        now.clear()
        return part, asked

    def rate(said, answers):
        return [word_hit(t, a) for t, a in zip(said, answers)]

    out = {}
    print(
        "facts  sentence question  new (n)      | prompt  ratio | untold  other | asked, s a write"
    )
    for k in (5, 10):
        got = {x: [] for x in ("sentence", "question", "prompt", "new", "untold", "other")}  # fmt: skip
        said, n_asked, seconds = [], [], []
        for w in chosen:
            mine = [f for f in facts if f["who"] == w]
            told, untold = mine[:k], mine[k:]
            rival = [f for f in facts if f["who"] == (w + 1) % len(names)][:5]
            text = " ".join(f"{f['sentence']} {f['answer']}." for f in told)
            held = [f["answer"] for f in told]
            questions = [f["question"] for f in told]
            prompt = say([f"{text}\n\n{q}" for q in questions])
            t = time.time()
            part, asked = write(text, names[w])
            seconds.append(time.time() - t)
            n_asked.append(len(asked))
            now["part"] = part
            answer = say(questions)
            others = say([f["question"] for f in untold + rival])
            got["sentence"] += rate(say([f["sentence"] for f in told]), held)
            now.clear()
            torch.cuda.empty_cache()
            hits = rate(answer, held)
            got["question"] += hits
            got["new"] += [h for h, q in zip(hits, questions) if q not in asked]
            got["prompt"] += rate(prompt, held)
            leak = [any(word_hit(t, a) for a in held) for t in others]
            got["untold"] += leak[: len(untold)]
            got["other"] += leak[len(untold) :]
            said += list(zip(questions, held, answer, prompt))
        r = {x: sum(v) / max(1, len(v)) for x, v in got.items()}
        out[k] = r | {"said": said}
        print(
            f"{k:<6} {r['sentence']:.3f}    {r['question']:.3f}     {r['new']:.3f} ({len(got['new'])})"
            f"   | {r['prompt']:.3f}   {r['question'] / r['prompt']:.2f}  | {r['untold']:.3f}   {r['other']:.3f}"
            f" | {sum(n_asked) / len(n_asked):.0f}, {sum(seconds) / len(seconds):.1f}   {time.time() - start:.0f} s",
            flush=True,
        )
    dest = (
        export.HERE
        / f"self_asked_dev_{'_'.join(map(str, (count, first, ridge, rank, decoys)))}.json"
    )
    dest.write_text(json.dumps(out, ensure_ascii=False, indent=0))
    for r in out[10]["said"][:14]:
        print("  ", r)


if __name__ == "__main__":
    main(*(type_(x) for type_, x in zip((int, int, float, int, int), sys.argv[1:])))
