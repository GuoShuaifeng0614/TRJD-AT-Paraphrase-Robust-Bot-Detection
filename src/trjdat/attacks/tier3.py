from __future__ import annotations
import random
from pathlib import Path


class LTPGapFilter:
    """Identify insertion gaps using LTP CWS/NER/DEP outputs.

    Gaps adjacent to named-entity spans or dependency relations listed in `blocked_labels`
    are excluded. Multi-character idioms kept as single CWS tokens have no internal gap,
    which operationalizes the manuscript's instruction not to insert inside fixed phrases.
    """
    def __init__(self, model_name="LTP/small", blocked_labels=("DE","POB","CMP")):
        from ltp import LTP
        self.ltp=LTP(model_name)
        self.blocked=set(blocked_labels)

    def admissible_gaps(self, text: str) -> tuple[list[str], list[int]]:
        result=self.ltp.pipeline([text], tasks=["cws","ner","dep"])
        tokens=list(result.cws[0])
        entity_token_idx=set()
        for item in (result.ner[0] or []):
            # LTP NER items are typically (tag,start,end).
            if len(item) >= 3:
                _, st, en = item[:3]
                entity_token_idx.update(range(int(st), int(en)+1))
        dep=result.dep[0]
        labels=list(dep["label"] if isinstance(dep, dict) else getattr(dep,"label",[]))
        heads=list(dep["head"] if isinstance(dep, dict) else getattr(dep,"head",[]))
        gaps=[]
        for gap in range(1, len(tokens)):
            left, right=gap-1, gap
            if left in entity_token_idx or right in entity_token_idx:
                continue
            blocked=False
            for child in (left,right):
                if child < len(labels) and str(labels[child]).upper() in self.blocked:
                    blocked=True
            if not blocked:
                gaps.append(gap)
        # Also permit clause boundaries at start/end only if tokens exist; this keeps the
        # attack conservative and avoids inserting into an entity-internal span.
        if tokens:
            gaps = [0] + gaps + [len(tokens)]
        return tokens, sorted(set(gaps))


def load_fillers(path: str, strict_size: int | None = 30) -> list[str]:
    vals=[x.strip() for x in Path(path).read_text(encoding="utf-8").splitlines() if x.strip() and not x.lstrip().startswith("#")]
    if strict_size is not None and len(vals) != strict_size:
        raise ValueError(f"Tier-3 paper mode requires exactly {strict_size} filler tokens; got {len(vals)}")
    return vals


class Tier3InsertionAttack:
    def __init__(self, fillers, gap_filter, semantic, threshold=.90, max_fraction=.10, attempts=10, seed=42):
        self.fillers=list(fillers); self.gap_filter=gap_filter; self.semantic=semantic
        self.threshold=threshold; self.max_fraction=max_fraction; self.attempts=attempts; self.rng=random.Random(seed)

    def _once(self, text: str, requested_k: int) -> str:
        tokens,gaps=self.gap_filter.admissible_gaps(text)
        k=min(int(requested_k), 3, int(self.max_fraction * len(tokens)))
        if k <= 0 or not gaps:
            return text
        chosen=self.rng.sample(gaps, k=min(k,len(gaps)))
        insertions={g:[] for g in chosen}
        for g in chosen:
            insertions[g].append(self.rng.choice(self.fillers))
        out=[]
        for i in range(len(tokens)+1):
            out.extend(insertions.get(i,[]))
            if i < len(tokens): out.append(tokens[i])
        return "".join(out)

    def attack(self, text: str, k: int) -> tuple[str,dict]:
        if k == 0: return text,{"accepted":True,"k":0,"similarity":1.0}
        for attempt in range(1,self.attempts+1):
            c=self._once(text,k)
            sim=self.semantic.cosine(text,c) if c != text else 1.0
            if sim >= self.threshold:
                return c,{"accepted":True,"k":k,"attempt":attempt,"similarity":sim}
        return text,{"accepted":False,"k":k,"reason":"semantic_filter_failed","similarity":1.0}
