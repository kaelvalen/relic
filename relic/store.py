"""The frozen model, and the one slot in which a trained part is tried before it is stored."""

from __future__ import annotations

import contextlib
import hashlib
import warnings

import torch

from relic.metrics import sym_kl
from relic.model import chat, chat_batch, load_model, lora_config

SYSTEM = (
    "Answer briefly."  # of training, the KL anchor, the divergence check and serving
)
# whose down_proj a trained part changes; not below the network's first layer, where the key chooses
LAYERS = {
    "Qwen/Qwen2.5-1.5B-Instruct": range(20, 26),
    "google/gemma-2-2b-it": range(14, 20),
}
SLOT = 16  # rank of the slot; a narrower part leaves the rest at zero
CANARIES = ["What is the capital of France?", "What is 7 times 8?"]
# never trained on, unlike CANARIES: the anchors understate an effect 17-fold (entry 69)
HELDOUT_CANARIES = [
    "What is the capital of Japan?",
    "Who wrote Romeo and Juliet?",
    "What is the boiling point of water in Celsius?",
    "How many continents are there?",
    "What is the largest planet in the solar system?",
    "Who painted the Mona Lisa?",
    "What is the chemical symbol for gold?",
    "In which year did World War II end?",
    "What language is spoken in Brazil?",
    "What is the square root of 81?",
    "What is 12 plus 15?",
    "What is 9 times 6?",
    "What is 100 divided by 4?",
    "Is 17 a prime number?",
    "Translate 'thank you' into Spanish.",
    "Give a synonym for 'happy'.",
    "What is the opposite of 'cold'?",
    "Write one sentence about the ocean.",
    "List three primary colors.",
    "What day comes after Monday?",
    "What is the currency of the United Kingdom?",
    "Which organ pumps blood through the body?",
    "What gas do plants absorb from the air?",
    "How many legs does a spider have?",
    "What is the freezing point of water in Fahrenheit?",
    "Who developed the theory of relativity?",
    "What is the tallest mountain on Earth?",
    "Which ocean is the largest?",
    "What is the main language of Germany?",
    "Name a programming language.",
    "What does CPU stand for?",
    "What is the past tense of 'go'?",
    "How many minutes are in an hour?",
    "What is the capital of Canada?",
    "Türkiye'nin başkenti neresidir?",
    "Quelle est la capitale de l'Italie ?",
    "Wie viele Tage hat eine Woche?",
    "¿Cuál es el color del cielo?",
    "Summarize: The cat sat on the mat.",
    "Answer yes or no: is the sun a star?",
]


class Store:
    system: str = SYSTEM
    revision: str | None = None
    steps, lr, kl_prompts = 16, 3e-4, CANARIES

    def __init__(self, model_name: str):
        self.tok, base = load_model(model_name)
        self.model_name, self.layers = model_name, list(LAYERS[model_name])
        self.revision = getattr(getattr(base, "config", None), "_commit_hash", None)
        if self.revision is None:
            warnings.warn(
                f"{model_name}: the model revision is unknown (no config._commit_hash),"
                " so the state hash cannot tell two revisions of these weights apart",
                UserWarning,
                stacklevel=2,
            )
        from peft import get_peft_model

        self.model = get_peft_model(base, lora_config(SLOT, self.layers))
        tag = f"{model_name}|r{SLOT}|cap1|rev={self.revision}"
        tag += f"|targets={['down_proj']}|layers={self.layers}"
        self.base_hash = hashlib.sha256(tag.encode()).hexdigest()
        self._base: dict[tuple, list[torch.Tensor]] = {}
        self._empty()

    # -- the slot ---------------------------------------------------------
    def _slot(self) -> dict[str, torch.nn.Parameter]:
        """The slot's tensors; an adapter in training has a name of its own."""
        return {
            n: p
            for n, p in self.model.named_parameters()
            if "lora_" in n and ".default." in n
        }

    @torch.no_grad()
    def _empty(self) -> None:
        for p in self._slot().values():
            p.zero_()

    @contextlib.contextmanager
    def holding(self, delta: dict):
        """The model with this one part in the slot; the slot is empty again afterwards."""
        slot = self._slot()
        try:
            with torch.no_grad():
                for n, ab in delta.items():
                    r = ab["A"].shape[0]
                    slot[n][:r].copy_(ab["A"])
                    slot[n.replace("lora_A", "lora_B")][:, :r].copy_(ab["B"])
            yield
        finally:
            self._empty()

    # -- readings ---------------------------------------------------------
    def messages(self, *turns: dict) -> list[dict]:
        return [{"role": "system", "content": self.system}, *turns]

    def encode(self, prompt: str) -> torch.Tensor:
        """Token ids of a question, up to where the answer starts."""
        ids = self.tok.apply_chat_template(
            self.messages({"role": "user", "content": prompt}),
            add_generation_prompt=True,
            return_tensors="pt",
        )
        ids = ids["input_ids"] if hasattr(ids, "keys") else ids
        return ids[0] if ids.dim() == 2 else ids

    def pad(self, seqs, device) -> tuple[torch.Tensor, torch.Tensor, list[int]]:
        """Sequences padded on the right: (ids, attention mask, lengths)."""
        lengths = [int(s.numel()) for s in seqs]
        shape = (len(seqs), max(lengths))
        ids = torch.full(shape, self.pad_id, dtype=seqs[0].dtype)
        mask = torch.zeros(shape, dtype=torch.long)
        for i, (s, n) in enumerate(zip(seqs, lengths)):
            ids[i, :n], mask[i, :n] = s, 1
        return ids.to(device), mask.to(device), lengths

    @property
    def pad_id(self) -> int:
        for name in ("pad_token_id", "eos_token_id"):
            if getattr(self.tok, name, None) is not None:
                return int(getattr(self.tok, name))
        return 0

    @staticmethod
    def last_logits(model, batch) -> list[torch.Tensor]:
        """The logits after the last token of each sequence of a padded batch."""
        ids, mask, lengths = batch
        logits = model(input_ids=ids, attention_mask=mask).logits
        rows = torch.arange(len(lengths), device=logits.device)
        last = torch.tensor([n - 1 for n in lengths], device=logits.device)
        return list(logits[rows, last].float())

    @torch.no_grad()
    def logits(self, prompts, batch_size: int = 16) -> list[torch.Tensor]:
        seqs = [self.encode(q) for q in prompts]
        out: list[torch.Tensor] = []
        for i in range(0, len(seqs), batch_size):
            batch = self.pad(seqs[i : i + batch_size], self.model.device)
            out += self.last_logits(self.model, batch)
        return out

    def base_logits(self, prompts) -> list[torch.Tensor]:
        """Logits of the unmodified model, read once per set of prompts."""
        key = tuple(prompts)
        if key not in self._base:
            with self.model.disable_adapter():
                self._base[key] = [t.cpu() for t in self.logits(prompts)]
        return self._base[key]

    def divergence(self, base: list[torch.Tensor], prompts) -> float:
        """Mean symmetric KL of the model as it is now from `base_logits(prompts)`."""
        ks = [sym_kl(b.to(n.device), n) for b, n in zip(base, self.logits(prompts))]
        return sum(ks) / len(ks)

    def answer(self, user: str, max_new_tokens: int = 64) -> str:
        messages = self.messages({"role": "user", "content": user})
        return chat(self.tok, self.model, messages, max_new_tokens=max_new_tokens)

    def answer_batch(
        self, users: list[str], max_new_tokens: int = 64, batch_size: int = 32
    ) -> list[str]:
        return chat_batch(
            self.tok,
            self.model,
            [self.messages({"role": "user", "content": u}) for u in users],
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
        )
