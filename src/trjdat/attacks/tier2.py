from __future__ import annotations
from dataclasses import dataclass, asdict
from trjdat.utils.text import token_set_jaccard


@dataclass
class CandidateRecord:
    text: str
    semantic_similarity: float
    jaccard: float
    admissible: bool


class MT5Paraphraser:
    def __init__(self, name_or_path: str, device: str | None = None):
        if not name_or_path:
            raise ValueError("Tier 2 requires the historical/local mT5-CP checkpoint; no substitute is silently selected.")
        import torch
        from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
        self.torch=torch
        self.tokenizer=AutoTokenizer.from_pretrained(name_or_path)
        self.model=AutoModelForSeq2SeqLM.from_pretrained(name_or_path)
        self.device=device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.model.to(self.device).eval()

    def generate(self, text: str, n: int=5, top_p: float=.90, temperature: float=.80, max_new_tokens: int=128) -> list[str]:
        enc=self.tokenizer(text, return_tensors="pt", truncation=True, max_length=128).to(self.device)
        with self.torch.no_grad():
            out=self.model.generate(**enc, do_sample=True, top_p=top_p, temperature=temperature,
                                    num_return_sequences=n, max_new_tokens=max_new_tokens)
        return self.tokenizer.batch_decode(out, skip_special_tokens=True)


class Tier2ParaphraseAttack:
    def __init__(self, generator, semantic, tier1_fallback, candidate_count=5, top_p=.90, temperature=.80,
                 similarity_threshold=.80, jaccard_ceiling=.50, fallback_budget=.10, max_new_tokens=128):
        self.generator=generator; self.semantic=semantic; self.tier1=tier1_fallback
        self.n=candidate_count; self.top_p=top_p; self.temperature=temperature
        self.threshold=similarity_threshold; self.jaccard_ceiling=jaccard_ceiling
        self.fallback_budget=fallback_budget; self.max_new_tokens=max_new_tokens

    def attack(self, text: str) -> tuple[str, dict]:
        candidates=self.generator.generate(text, n=self.n, top_p=self.top_p, temperature=self.temperature,
                                           max_new_tokens=self.max_new_tokens)
        records=[]
        for c in candidates:
            sim=self.semantic.cosine(text,c)
            jac=token_set_jaccard(text,c)
            records.append(CandidateRecord(c, sim, jac, sim >= self.threshold and jac <= self.jaccard_ceiling))
        admissible=[r for r in records if r.admissible]
        if admissible:
            best=max(admissible, key=lambda r:r.semantic_similarity)
            return best.text, {"fallback": False, "selected": asdict(best), "candidates": [asdict(x) for x in records]}
        fallback, meta=self.tier1.attack(text, self.fallback_budget)
        return fallback, {"fallback": True, "fallback_meta": meta, "candidates": [asdict(x) for x in records]}
