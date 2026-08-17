from __future__ import annotations
from dataclasses import dataclass
import random
import re
import jieba.posseg as pseg
from trjdat.utils.text import is_punctuation, is_numeric, is_structural_token

ENTITY_POS_PREFIXES = ("nr", "ns", "nt", "nz")
CONTENT_POS_PREFIXES = ("n", "v", "a", "d", "i", "l")


class HowNetCandidates:
    def __init__(self, top_k: int = 5):
        import OpenHowNet
        self.db = OpenHowNet.HowNetDict()
        self.top_k = top_k

    def get(self, word: str) -> list[str]:
        try:
            result = self.db.get_nearest_words(word, language="zh", K=self.top_k, merge=True)
        except Exception:
            return []
        if isinstance(result, dict):
            vals = []
            for v in result.values():
                vals.extend(v if isinstance(v, list) else [])
            result = vals
        return [str(x) for x in (result or []) if str(x) != word][: self.top_k]


class MacBERTMLMCandidates:
    def __init__(self, name_or_path: str, top_k: int = 5, device: str | None = None):
        import torch
        from transformers import AutoTokenizer, AutoModelForMaskedLM
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(name_or_path)
        self.model = AutoModelForMaskedLM.from_pretrained(name_or_path)
        self.device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()
        self.top_k = top_k

    def get(self, text: str, start: int, end: int) -> list[str]:
        mask = self.tokenizer.mask_token
        if not mask:
            return []
        masked = text[:start] + mask + text[end:]
        enc = self.tokenizer(masked, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        ids = enc["input_ids"][0]
        mask_id = self.tokenizer.mask_token_id
        pos = (ids == mask_id).nonzero(as_tuple=False)
        if len(pos) == 0:
            return []
        with self.torch.no_grad():
            logits = self.model(**enc).logits[0, pos[0].item()]
        top = logits.topk(self.top_k).indices.tolist()
        toks = self.tokenizer.convert_ids_to_tokens(top)
        out=[]
        for t in toks:
            t = t.replace("##", "").strip()
            if t and t != text[start:end] and re.search(r"[\u4e00-\u9fffA-Za-z]", t):
                out.append(t)
        return out[: self.top_k]


@dataclass
class TokenSpan:
    token: str
    pos: str
    start: int
    end: int


def _spans(text: str) -> list[TokenSpan]:
    spans=[]; cursor=0
    for pair in pseg.cut(text):
        token, pos = pair.word, pair.flag
        idx = text.find(token, cursor)
        if idx < 0:
            idx = cursor
        spans.append(TokenSpan(token, pos, idx, idx+len(token)))
        cursor = idx + len(token)
    return spans


def _admissible(s: TokenSpan) -> bool:
    if s.pos.startswith(ENTITY_POS_PREFIXES): return False
    if not s.pos.startswith(CONTENT_POS_PREFIXES): return False
    if is_punctuation(s.token) or is_numeric(s.token) or is_structural_token(s.token): return False
    return True


class Tier1SynonymAttack:
    def __init__(self, hownet, mlm, semantic, threshold=0.85, attempts=3, reduced_budget_factor=0.5, seed=42):
        self.hownet=hownet; self.mlm=mlm; self.semantic=semantic
        self.threshold=threshold; self.attempts=attempts; self.reduced_budget_factor=reduced_budget_factor
        self.rng=random.Random(seed)

    def _once(self, text: str, budget: float) -> str:
        spans=_spans(text)
        cand=[s for s in spans if _admissible(s)]
        if budget <= 0 or not cand:
            return text
        n=max(1, int(budget * len(spans)))  # positive budgets enforce at least one admissible substitution
        chosen=self.rng.sample(cand, k=min(n, len(cand)))
        replacements=[]
        for s in chosen:
            pool=[]
            pool.extend(self.hownet.get(s.token))
            pool.extend(self.mlm.get(text, s.start, s.end))
            pool=list(dict.fromkeys(x for x in pool if x and x != s.token))
            if pool:
                replacements.append((s.start,s.end,self.rng.choice(pool)))
        out=text
        for st,en,r in sorted(replacements, reverse=True):
            out=out[:st]+r+out[en:]
        return out

    def attack(self, text: str, budget: float) -> tuple[str, dict]:
        if budget == 0:
            return text, {"accepted": True, "budget": 0.0, "similarity": 1.0}
        for effective in [budget, budget*self.reduced_budget_factor]:
            for attempt in range(1, self.attempts+1):
                candidate=self._once(text,effective)
                sim=self.semantic.cosine(text,candidate) if candidate != text else 1.0
                if sim >= self.threshold:
                    return candidate, {"accepted": True, "budget": effective, "attempt": attempt, "similarity": sim}
        return text, {"accepted": False, "budget": budget, "similarity": 1.0, "reason": "semantic_filter_failed"}
