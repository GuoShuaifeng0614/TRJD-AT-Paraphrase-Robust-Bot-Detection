from trjdat.attacks.tier2 import Tier2ParaphraseAttack

class Gen:
    def generate(self,*a,**k): return ["甲乙", "甲丙", "完全不同", "甲乙丁", "甲"]
class Sem:
    def cosine(self,a,b): return {"甲乙":.81,"甲丙":.85,"完全不同":.95,"甲乙丁":.82,"甲":.79}[b]
class Fallback:
    def attack(self,text,budget): return "fallback",{"budget":budget}

def test_highest_similarity_among_admissible(monkeypatch):
    # Patch Jaccard so that the .95 candidate is rejected by overlap, leaving .85 as best.
    import trjdat.attacks.tier2 as mod
    vals={"甲乙":.4,"甲丙":.4,"完全不同":.8,"甲乙丁":.4,"甲":.4}
    monkeypatch.setattr(mod,"token_set_jaccard",lambda a,b:vals[b])
    atk=Tier2ParaphraseAttack(Gen(),Sem(),Fallback(),similarity_threshold=.8,jaccard_ceiling=.5)
    out,meta=atk.attack("原文")
    assert out=="甲丙" and meta["fallback"] is False
